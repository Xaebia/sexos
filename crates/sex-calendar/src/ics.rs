// SPDX-License-Identifier: GPL-3.0-only
//! iCalendar (RFC 5545) import and export.
//!
//! Import reads the VEVENTs of a `.ics` file: DTSTART and DTEND as dates or date-times
//! (UTC `Z` or floating), SUMMARY, LOCATION, DESCRIPTION, UID, RRULE, EXDATE, RDATE,
//! RECURRENCE-ID, SEQUENCE, ORGANIZER, ATTENDEE (with PARTSTAT, RSVP and CN), the
//! TRIGGER of each VALARM, and the calendar's METHOD (a REQUEST is an invitation).
//! Lines are unfolded first (a line starting with a space or tab continues the one
//! before) and text values unescaped (`\n`, `\,`, `\;`, `\\`). Anything else in the
//! file, other components included, is skipped, so a calendar from any program
//! imports what it can.
//!
//! Export writes the same fields back, folded at 75 octets, so an event survives the
//! trip to a CalDAV server and back; [`reply`] writes the METHOD:REPLY answer to an
//! invitation for the mail program to send.
use crate::{Attendee, Date, Event, PartStat, Rule};
use alloc::borrow::Cow;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec::Vec;

/// Defensive bounds for untrusted iCalendar input (CalDAV / mail attachments).
const MAX_DURATION_LEN: usize = 256;
const MAX_LINES: usize = 100_000;
const MAX_RAW_LINES: usize = MAX_LINES * 4;
const MAX_LINE_BYTES: usize = 64 * 1024;
const MAX_PARAMS: usize = 64;
const MAX_EVENTS: usize = 10_000;
const MAX_DATES_PER_EVENT: usize = 1_024;
const MAX_ALARMS_PER_EVENT: usize = 64;
const MAX_ATTENDEES_PER_EVENT: usize = 512;

fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() { return s.len(); }
    let mut i = max_bytes;
    while i > 0 && !s.is_char_boundary(i) { i -= 1; }
    i
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The text has no BEGIN:VCALENDAR: not an iCalendar file.
    NotCalendar,
}

/// A DATE or DATE-TIME value: the day, the minute of that day if a time was given, and
/// whether that time is UTC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct When { pub date: Date, pub minute: Option<u16>, pub utc: bool }

/// Carry-free, borrow-free 32-byte-unrolled SWAR scan for `needle` in `hay`.
const LO7: u64 = 0x7F7F_7F7F_7F7F_7F7F;

#[inline(always)]
fn eq_mask(word: u64, splat: u64) -> u64 {
    let x = word ^ splat;
    !(((x & LO7).wrapping_add(LO7)) | x | LO7)
}

#[inline]
fn find_byte(hay: &[u8], needle: u8) -> Option<usize> {
    let splat = u64::from_ne_bytes([needle; 8]);
    let len = hay.len();
    let mut i = 0;
    while i + 32 <= len {
        let m0 = eq_mask(u64::from_le_bytes(hay[i..i + 8].try_into().unwrap()), splat);
        let m1 = eq_mask(u64::from_le_bytes(hay[i + 8..i + 16].try_into().unwrap()), splat);
        let m2 = eq_mask(u64::from_le_bytes(hay[i + 16..i + 24].try_into().unwrap()), splat);
        let m3 = eq_mask(u64::from_le_bytes(hay[i + 24..i + 32].try_into().unwrap()), splat);
        if (m0 | m1 | m2 | m3) != 0 {
            if m0 != 0 { return Some(i + (m0.trailing_zeros() >> 3) as usize); }
            if m1 != 0 { return Some(i + 8 + (m1.trailing_zeros() >> 3) as usize); }
            if m2 != 0 { return Some(i + 16 + (m2.trailing_zeros() >> 3) as usize); }
            return Some(i + 24 + (m3.trailing_zeros() >> 3) as usize);
        }
        i += 32;
    }
    while i + 8 <= len {
        let m = eq_mask(u64::from_le_bytes(hay[i..i + 8].try_into().unwrap()), splat);
        if m != 0 { return Some(i + (m.trailing_zeros() >> 3) as usize); }
        i += 8;
    }
    while i < len {
        if hay[i] == needle { return Some(i); }
        i += 1;
    }
    None
}

#[inline(always)]
fn digits2(b: &[u8]) -> Option<u32> {
    let (a, c) = (b[0].wrapping_sub(b'0'), b[1].wrapping_sub(b'0'));
    (a <= 9 && c <= 9).then_some(a as u32 * 10 + c as u32)
}

#[inline(always)]
fn digits4(b: &[u8]) -> Option<i32> {
    Some(digits2(&b[0..2])? as i32 * 100 + digits2(&b[2..4])? as i32)
}

/// `20260316`, `20260316T090000` or `20260316T090000Z`.
pub fn parse_when(text: &str) -> Option<When> {
    let b = text.as_bytes();
    if b.len() < 8 { return None; }
    let date = Date::new(digits4(&b[0..4])?, digits2(&b[4..6])? as u8, digits2(&b[6..8])? as u8)?;
    if b.len() == 8 { return Some(When { date, minute: None, utc: false }); }
    if b[8] != b'T' || b.len() < 15 { return None; }
    let (h, m, s) = (digits2(&b[9..11])?, digits2(&b[11..13])?, digits2(&b[13..15])?);
    if h > 23 || m > 59 || s > 60 { return None; }
    let utc = match &b[15..] { b"" => false, b"Z" => true, _ => return None };
    Some(When { date, minute: Some((h * 60 + m) as u16), utc })
}

/// A DURATION (`-PT15M`, `P1D`, `-P1DT2H`, `PT0S`, `P2W`) in whole minutes, rounded
/// towards zero. Returns `None` on malformed syntax or integer overflow.
pub fn parse_duration(text: &str) -> Option<i64> {
    let t = text.trim();
    if t.is_empty() || t.len() > MAX_DURATION_LEN { return None; }
    let (neg, t) = match t.as_bytes().first()? {
        b'-' => (true, &t[1..]),
        b'+' => (false, &t[1..]),
        _ => (false, t),
    };
    let t = t.strip_prefix('P').or_else(|| t.strip_prefix('p'))?;
    let mut seconds: i64 = 0;
    let mut num: i64 = 0;
    let mut has_digits = false;
    let mut in_time = false;
    let mut time_any = false;
    let mut any = false;
    for c in t.chars() {
        match c.to_ascii_uppercase() {
            '0'..='9' => {
                num = num.checked_mul(10)?.checked_add((c as u8 - b'0') as i64)?;
                has_digits = true;
            }
            'T' if !in_time && !has_digits => in_time = true,
            u => {
                if !has_digits { return None; }
                let factor: i64 = match (u, in_time) {
                    ('W', false) => 604_800,
                    ('D', false) => 86_400,
                    ('H', true) => 3_600,
                    ('M', true) => 60,
                    ('S', true) => 1,
                    _ => return None,
                };
                let part = num.checked_mul(factor)?;
                seconds = seconds.checked_add(part)?;
                num = 0;
                has_digits = false;
                any = true;
                if in_time { time_any = true; }
            }
        }
    }
    if !any || has_digits || (in_time && !time_any) { return None; }
    let signed = if neg { seconds.checked_neg()? } else { seconds };
    Some(signed / 60)
}

/// Streams unfolded content lines with the exact RFC 5545 + untrusted-input bounds
/// of [`unfold`], allocating only when a line is actually folded across CRLF/LF.
fn for_each_unfolded(text: &str, mut f: impl FnMut(&str)) {
    let mut cur: Cow<'_, str> = Cow::Borrowed("");
    let mut has_cur = false;
    let mut emitted_lines = 0usize;
    for (raw_idx, raw) in text.split('\n').enumerate() {
        if raw_idx >= MAX_RAW_LINES { break; }
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if matches!(line.as_bytes().first(), Some(b' ' | b'\t')) && has_cur {
            let tail = &line[1..];
            let room = MAX_LINE_BYTES.saturating_sub(cur.len());
            if room > 0 {
                cur.to_mut().push_str(&tail[..floor_char_boundary(tail, room)]);
            }
        } else if line.is_empty() {
            continue;
        } else {
            if has_cur {
                f(&cur);
            }
            if emitted_lines >= MAX_LINES {
                has_cur = false;
                break;
            }
            let end = floor_char_boundary(line, MAX_LINE_BYTES);
            cur = Cow::Borrowed(&line[..end]);
            emitted_lines += 1;
            has_cur = true;
        }
    }
    if has_cur {
        f(&cur);
    }
}

/// Joins folded lines: CRLF (or LF) followed by one space or tab is not a line break.
/// Bounds line count and per-line byte length on untrusted input while preserving
/// UTF-8 character boundaries.
pub fn unfold(text: &str) -> Vec<String> {
    let mut lines: Vec<String> = Vec::with_capacity((text.len() / 64).min(256));
    for_each_unfolded(text, |line| lines.push(String::from(line)));
    lines
}

/// A TEXT value as written, escapes resolved.
pub fn unescape(value: &str) -> String {
    match unescape_cow(value) {
        Cow::Borrowed(s) => String::from(s),
        Cow::Owned(s) => s,
    }
}

#[inline]
fn unescape_cow(value: &str) -> Cow<'_, str> {
    let b = value.as_bytes();
    let Some(first) = find_byte(b, b'\\') else { return Cow::Borrowed(value); };
    let mut out = String::with_capacity(b.len());
    out.push_str(&value[..first]);
    let mut i = first;
    while i < b.len() {
        let Some(rel) = find_byte(&b[i..], b'\\') else {
            out.push_str(&value[i..]);
            break;
        };
        let at = i + rel;
        if at > i { out.push_str(&value[i..at]); }
        if at + 1 < b.len() {
            match b[at + 1] {
                b'n' | b'N' => { out.push('\n'); i = at + 2; }
                _ => {
                    let next = value[at + 1..].chars().next().unwrap();
                    out.push(next);
                    i = at + 1 + next.len_utf8();
                }
            }
        } else {
            break;
        }
    }
    Cow::Owned(out)
}

/// Zero-allocation single-pass byte scan producing `(raw_name, raw_value)` and filling
/// `params` with trimmed byte-offset spans `(k_start, k_end, v_start, v_end)` into `line`.
#[inline]
fn split_line_raw<'a>(line: &'a str, params: &mut Vec<(usize, usize, usize, usize)>) -> Option<(&'a str, &'a str)> {
    params.clear();
    let b = line.as_bytes();
    let mut quoted = false;
    let mut colon = None;
    let mut name: Option<&'a str> = None;
    let mut start = 0usize;
    let push_param = |params: &mut Vec<(usize, usize, usize, usize)>, s: usize, e: usize| {
        if params.len() >= MAX_PARAMS { return; }
        let part = &line[s..e];
        let Some(eq) = find_byte(part.as_bytes(), b'=') else { return };
        let k_raw = &part[..eq];
        let k_lead = k_raw.len() - k_raw.trim_start().len();
        let k_trim = k_raw.trim_end();
        let v_raw = &part[eq + 1..];
        let v_lead = v_raw.len() - v_raw.trim_start_matches('"').len();
        let v_trim = v_raw.trim_end_matches('"');
        let v_end = eq + 1 + v_trim.len();
        let v_start = (eq + 1 + v_lead).min(v_end);
        params.push((s + k_lead, s + k_trim.len(), s + v_start, s + v_end));
    };
    for (i, &ch) in b.iter().enumerate() {
        if ch == b'"' {
            quoted = !quoted;
        } else if !quoted {
            if ch == b':' {
                if name.is_none() {
                    name = Some(line[start..i].trim());
                } else {
                    push_param(params, start, i);
                }
                colon = Some(i);
                break;
            } else if ch == b';' {
                if name.is_none() {
                    name = Some(line[start..i].trim());
                } else {
                    push_param(params, start, i);
                }
                start = i + 1;
            }
        }
    }
    let colon = colon?;
    Some((name.unwrap_or(""), &line[colon + 1..]))
}

/// One content line: its name (upper case), its parameters and its value. The value
/// starts at the first colon outside a quoted parameter value.
pub fn split_line(line: &str) -> Option<(String, Vec<(String, String)>, &str)> {
    let mut raw_params = Vec::with_capacity(8);
    let (name, value) = split_line_raw(line, &mut raw_params)?;
    let params = raw_params
        .into_iter()
        .map(|(ks, ke, vs, ve)| (line[ks..ke].to_ascii_uppercase(), String::from(&line[vs..ve])))
        .collect();
    Some((name.to_ascii_uppercase(), params, value))
}

#[inline]
fn param_raw<'a>(line: &'a str, params: &[(usize, usize, usize, usize)], name: &str) -> Option<&'a str> {
    params
        .iter()
        .find(|&&(ks, ke, _, _)| line[ks..ke].eq_ignore_ascii_case(name))
        .map(|&(_, _, vs, ve)| &line[vs..ve])
}

/// The fields of a VEVENT as they are read.
#[derive(Default)]
struct Draft { start: Option<When>, end: Option<When>, duration: Option<i64>, event: Event }

/// The events of an `.ics` file, in file order. An event without a usable DTSTART is
/// skipped, as is one left open at the end of the file.
pub fn import(text: &str) -> Result<Vec<Event>, Error> {
    let mut saw_calendar = false;
    let mut events = Vec::new();
    let mut current: Option<Draft> = None;
    // How deep in nested components (VALARM), and whether the innermost is a VALARM.
    let mut nested: usize = 0;
    let mut in_alarm = false;
    let mut request = false;
    let mut params: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(8);
    for_each_unfolded(text, |line| {
        if !saw_calendar && line.trim().eq_ignore_ascii_case("BEGIN:VCALENDAR") {
            saw_calendar = true;
        }
        let Some((name, value)) = split_line_raw(line, &mut params) else { return };
        let vtrim = value.trim();
        let nb = name.as_bytes();
        if let Some(c) = current.as_mut() {
            if nb.len() == 5 && name.eq_ignore_ascii_case("BEGIN") {
                nested = nested.saturating_add(1);
                in_alarm = nested == 1 && vtrim.eq_ignore_ascii_case("VALARM");
                return;
            }
            if nb.len() == 3 && name.eq_ignore_ascii_case("END") {
                if nested > 0 {
                    nested -= 1;
                    in_alarm = false;
                    return;
                }
                if vtrim.eq_ignore_ascii_case("VEVENT") {
                    let d = current.take().unwrap();
                    if events.len() < MAX_EVENTS {
                        if let Some(e) = finish(d) { events.push(e); }
                    }
                }
                return;
            }
            if in_alarm && nb.len() == 7 && name.eq_ignore_ascii_case("TRIGGER") {
                // Relative to the start, or (VALUE=DATE-TIME) a moment of its own.
                let minutes = match param_raw(line, &params, "VALUE") {
                    Some(v) if v.eq_ignore_ascii_case("DATE-TIME") => parse_when(vtrim).zip(c.start).and_then(|(at, s)| {
                        let start_min = s.date.days().checked_mul(1440)?.checked_add(s.minute.unwrap_or(0) as i64)?;
                        let at_min = at.date.days().checked_mul(1440)?.checked_add(at.minute.unwrap_or(0) as i64)?;
                        start_min.checked_sub(at_min)
                    }),
                    _ => parse_duration(value).and_then(i64::checked_neg),
                };
                if let Some(m) = minutes {
                    if c.event.alarms.len() < MAX_ALARMS_PER_EVENT
                        && param_raw(line, &params, "RELATED").map_or(true, |r| !r.eq_ignore_ascii_case("END"))
                    {
                        c.event.alarms.push(m.clamp(-100_000, 100_000) as i32);
                    }
                }
                return;
            }
            if nested > 0 { return; }
            match nb.len() {
                3 => if name.eq_ignore_ascii_case("UID") { c.event.uid = String::from(vtrim); },
                5 => if name.eq_ignore_ascii_case("DTEND") { c.end = parse_when(vtrim); }
                     else if name.eq_ignore_ascii_case("RRULE") { c.event.rule = if value.is_ascii() { Rule::parse(value) } else { None }; }
                     else if name.eq_ignore_ascii_case("RDATE") {
                         let room = MAX_DATES_PER_EVENT.saturating_sub(c.event.rdates.len());
                         c.event.rdates.extend(value.split(',').filter_map(|v| parse_when(v.trim())).map(|w| w.date).take(room));
                     },
                6 => if name.eq_ignore_ascii_case("EXDATE") {
                         let room = MAX_DATES_PER_EVENT.saturating_sub(c.event.exdates.len());
                         c.event.exdates.extend(value.split(',').filter_map(|v| parse_when(v.trim())).map(|w| w.date).take(room));
                     },
                7 => if name.eq_ignore_ascii_case("DTSTART") { c.start = parse_when(vtrim); }
                     else if name.eq_ignore_ascii_case("SUMMARY") { c.event.title = unescape(value); },
                8 => if name.eq_ignore_ascii_case("DURATION") { c.duration = parse_duration(value); }
                     else if name.eq_ignore_ascii_case("LOCATION") { c.event.location = unescape(value); }
                     else if name.eq_ignore_ascii_case("SEQUENCE") { c.event.sequence = vtrim.parse().unwrap_or(0); }
                     else if name.eq_ignore_ascii_case("ATTENDEE") && c.event.attendees.len() < MAX_ATTENDEES_PER_EVENT {
                         c.event.attendees.push(Attendee {
                             address: String::from(vtrim),
                             name: String::from(param_raw(line, &params, "CN").unwrap_or("")),
                             partstat: PartStat::parse(param_raw(line, &params, "PARTSTAT").unwrap_or("NEEDS-ACTION")),
                             rsvp: param_raw(line, &params, "RSVP").is_some_and(|r| r.eq_ignore_ascii_case("TRUE")),
                         });
                     },
                9 => if name.eq_ignore_ascii_case("ORGANIZER") { c.event.organizer = String::from(vtrim); },
                11 => if name.eq_ignore_ascii_case("DESCRIPTION") { c.event.description = unescape(value); },
                13 => if name.eq_ignore_ascii_case("RECURRENCE-ID") { c.event.recurrence_id = parse_when(vtrim).map(|w| w.date); },
                _ => {}
            }
        } else if nb.len() == 6 && name.eq_ignore_ascii_case("METHOD") {
            request = vtrim.eq_ignore_ascii_case("REQUEST");
        } else if nb.len() == 5 && name.eq_ignore_ascii_case("BEGIN") && vtrim.eq_ignore_ascii_case("VEVENT") {
            if events.len() < MAX_EVENTS { current = Some(Draft::default()); }
        }
    });
    if !saw_calendar { return Err(Error::NotCalendar); }
    if request {
        for e in &mut events { e.invitation = e.attendees.iter().any(|a| a.partstat == PartStat::NeedsAction); }
    }
    // An occurrence moved or changed elsewhere in the file is not also shown in place.
    let mut moved: BTreeMap<String, Vec<Date>> = BTreeMap::new();
    for e in &events {
        if let Some(r) = e.recurrence_id {
            if !e.uid.is_empty() {
                let entry = moved.entry(e.uid.clone()).or_default();
                if entry.len() < MAX_DATES_PER_EVENT { entry.push(r); }
            }
        }
    }
    if !moved.is_empty() {
        for days in moved.values_mut() {
            days.sort_unstable();
            days.dedup();
        }
        for e in events.iter_mut().filter(|e| e.recurrence_id.is_none() && !e.uid.is_empty()) {
            let Some(days) = moved.get(&e.uid) else { continue };
            if e.exdates.len() >= MAX_DATES_PER_EVENT { continue; }
            if days.len() > 16 || e.exdates.len() > 16 {
                let mut seen: BTreeSet<Date> = e.exdates.iter().copied().collect();
                for &day in days {
                    if e.exdates.len() >= MAX_DATES_PER_EVENT { break; }
                    if seen.insert(day) { e.exdates.push(day); }
                }
            } else {
                for &day in days {
                    if e.exdates.len() >= MAX_DATES_PER_EVENT { break; }
                    if !e.exdates.contains(&day) { e.exdates.push(day); }
                }
            }
        }
    }
    Ok(events)
}

fn finish(d: Draft) -> Option<Event> {
    let start = d.start?;
    let mut e = d.event;
    let first = start.date.days();
    let max_date = Date { year: 9999, month: 12, day: 31 };
    let max_days = max_date.days();
    // A DATE end is exclusive (an all-day event on the 15th ends on the 16th); a
    // DATE-TIME end covers its own day unless it is exactly midnight.
    let end = d.end.or_else(|| d.duration.map(|m| {
        let start_min = first.saturating_mul(1440).saturating_add(start.minute.unwrap_or(0) as i64);
        let at = start_min.saturating_add(m.max(0));
        let end_days = at.div_euclid(1440);
        if end_days > max_days {
            When { date: max_date, minute: start.minute.map(|_| 1439), utc: start.utc }
        } else {
            When { date: Date::from_days(end_days), minute: start.minute.map(|_| at.rem_euclid(1440) as u16), utc: start.utc }
        }
    }));
    let span = match end {
        Some(e) if e.minute.is_none() || e.minute == Some(0) => e.date.days().saturating_sub(first),
        Some(e) => e.date.days().saturating_sub(first).saturating_add(1),
        None => 1,
    };
    e.start = start.date;
    e.time = start.minute.map(|a| (a, end.and_then(|e| e.minute).unwrap_or(a)));
    e.utc = start.utc;
    e.span = span.clamp(1, 3660) as u32;
    if e.title.is_empty() { e.title = String::from("(untitled)"); }
    Some(e)
}

/// Streaming 75-octet content-line writer that strips raw CR/LF so caller fields
/// cannot inject extra iCalendar lines, avoiding intermediate `String` allocations.
struct Folder<'a> {
    out: &'a mut String,
    width: usize,
}

impl<'a> Folder<'a> {
    #[inline]
    fn new(out: &'a mut String) -> Self { Self { out, width: 0 } }

    #[inline]
    fn push_raw_ascii_nocrlf(&mut self, s: &str) {
        let b = s.as_bytes();
        let mut off = 0;
        while off < b.len() {
            let room = 75usize.saturating_sub(self.width);
            if room == 0 {
                self.out.push_str("\r\n ");
                self.width = 1;
                continue;
            }
            let take = room.min(b.len() - off);
            self.out.push_str(&s[off..off + take]);
            self.width += take;
            off += take;
        }
    }

    #[inline]
    fn push_str(&mut self, s: &str) {
        if s.is_ascii() {
            let b = s.as_bytes();
            if find_byte(b, b'\r').is_none() && find_byte(b, b'\n').is_none() {
                self.push_raw_ascii_nocrlf(s);
                return;
            }
            let mut start = 0;
            for (i, &ch) in b.iter().enumerate() {
                if ch == b'\r' || ch == b'\n' {
                    if i > start { self.push_raw_ascii_nocrlf(&s[start..i]); }
                    start = i + 1;
                }
            }
            if start < b.len() { self.push_raw_ascii_nocrlf(&s[start..]); }
            return;
        }
        for c in s.chars() {
            if matches!(c, '\r' | '\n') { continue; }
            let clen = c.len_utf8();
            if self.width + clen > 75 { self.out.push_str("\r\n "); self.width = 1; }
            self.out.push(c);
            self.width += clen;
        }
    }

    #[inline]
    fn push_escaped(&mut self, value: &str) {
        let b = value.as_bytes();
        let mut start = 0;
        let mut i = 0;
        while i < b.len() {
            let rep = match b[i] {
                b'\\' => "\\\\",
                b';' => "\\;",
                b',' => "\\,",
                b'\n' => "\\n",
                b'\r' => "",
                _ => { i += 1; continue; }
            };
            if i > start { self.push_str(&value[start..i]); }
            if !rep.is_empty() { self.push_raw_ascii_nocrlf(rep); }
            i += 1;
            start = i;
        }
        if start < b.len() { self.push_str(&value[start..]); }
    }

    #[inline]
    fn push_no_quotes(&mut self, value: &str) {
        let b = value.as_bytes();
        let Some(first) = find_byte(b, b'"') else { self.push_str(value); return; };
        if first > 0 { self.push_str(&value[..first]); }
        let mut i = first + 1;
        while i < b.len() {
            match find_byte(&b[i..], b'"') {
                Some(rel) => {
                    if rel > 0 { self.push_str(&value[i..i + rel]); }
                    i += rel + 1;
                }
                None => {
                    self.push_str(&value[i..]);
                    break;
                }
            }
        }
    }

    #[inline]
    fn push_u32(&mut self, mut v: u32) {
        let mut buf = [0u8; 10];
        let mut i = buf.len();
        loop {
            i -= 1;
            buf[i] = b'0' + (v % 10) as u8;
            v /= 10;
            if v == 0 { break; }
        }
        let s = core::str::from_utf8(&buf[i..]).unwrap();
        self.push_raw_ascii_nocrlf(s);
    }

    #[inline]
    fn push_date(&mut self, d: Date) {
        let mut buf = [0u8; 8];
        let y = d.year.unsigned_abs();
        let neg = d.year < 0;
        if neg || y > 9999 {
            let mut f_tmp = String::with_capacity(12);
            let _ = core::fmt::Write::write_fmt(&mut f_tmp, format_args!("{:04}{:02}{:02}", d.year, d.month, d.day));
            self.push_raw_ascii_nocrlf(&f_tmp);
            return;
        }
        buf[0] = b'0' + ((y / 1000) % 10) as u8;
        buf[1] = b'0' + ((y / 100) % 10) as u8;
        buf[2] = b'0' + ((y / 10) % 10) as u8;
        buf[3] = b'0' + (y % 10) as u8;
        buf[4] = b'0' + (d.month / 10) % 10;
        buf[5] = b'0' + d.month % 10;
        buf[6] = b'0' + (d.day / 10) % 10;
        buf[7] = b'0' + d.day % 10;
        self.push_raw_ascii_nocrlf(core::str::from_utf8(&buf).unwrap());
    }

    #[inline]
    fn push_stamp(&mut self, d: Date, minute: u16, utc: bool) {
        self.push_date(d);
        let h = (minute / 60) as u8;
        let m = (minute % 60) as u8;
        let buf = [
            b'T',
            b'0' + (h / 10) % 10,
            b'0' + h % 10,
            b'0' + (m / 10) % 10,
            b'0' + m % 10,
            b'0',
            b'0',
            b'Z',
        ];
        let len = if utc { 8 } else { 7 };
        self.push_raw_ascii_nocrlf(core::str::from_utf8(&buf[..len]).unwrap());
    }

    #[inline]
    fn finish(self) { self.out.push_str("\r\n"); }
}

fn push_dates(out: &mut String, name: &str, list: &[Date], time: Option<(u16, u16)>, utc: bool) {
    if list.is_empty() { return; }
    let mut f = Folder::new(out);
    f.push_raw_ascii_nocrlf(name);
    if time.is_none() { f.push_raw_ascii_nocrlf(";VALUE=DATE"); }
    f.push_raw_ascii_nocrlf(":");
    for (i, d) in list.iter().enumerate() {
        if i > 0 { f.push_raw_ascii_nocrlf(","); }
        match time {
            Some((a, _)) => f.push_stamp(*d, a, utc),
            None => f.push_date(*d),
        }
    }
    f.finish();
}

/// One VEVENT. `dtstamp` is the moment it is written, as `YYYYMMDDTHHMMSSZ`.
pub fn write_event(out: &mut String, e: &Event, dtstamp: &str) {
    out.push_str("BEGIN:VEVENT\r\n");
    if !e.uid.is_empty() {
        let mut f = Folder::new(out);
        f.push_raw_ascii_nocrlf("UID:"); f.push_str(&e.uid); f.finish();
    }
    {
        let mut f = Folder::new(out);
        f.push_raw_ascii_nocrlf("DTSTAMP:"); f.push_str(dtstamp); f.finish();
    }
    match e.time {
        None => {
            let mut f = Folder::new(out);
            f.push_raw_ascii_nocrlf("DTSTART;VALUE=DATE:"); f.push_date(e.start); f.finish();
            let mut f = Folder::new(out);
            f.push_raw_ascii_nocrlf("DTEND;VALUE=DATE:"); f.push_date(e.start.add_days(e.span.max(1) as i64)); f.finish();
        }
        Some((a, b)) => {
            let mut f = Folder::new(out);
            f.push_raw_ascii_nocrlf("DTSTART:"); f.push_stamp(e.start, a, e.utc); f.finish();
            // The end lies on the event's last day, or the day after when it is midnight.
            let last = e.start.add_days(e.span.max(1) as i64 - 1);
            let end = if b == 0 && e.span > 1 { (last.add_days(1), 0) } else { (last, b) };
            if end != (e.start, a) {
                let mut f = Folder::new(out);
                f.push_raw_ascii_nocrlf("DTEND:"); f.push_stamp(end.0, end.1, e.utc); f.finish();
            }
        }
    }
    if let Some(r) = e.recurrence_id { push_dates(out, "RECURRENCE-ID", &[r], e.time, e.utc); }
    if let Some(r) = &e.rule {
        let mut f = Folder::new(out);
        f.push_raw_ascii_nocrlf("RRULE:");
        let mut tmp = String::new();
        let _ = core::fmt::Write::write_fmt(&mut tmp, format_args!("{r}"));
        f.push_str(&tmp);
        f.finish();
    }
    push_dates(out, "EXDATE", &e.exdates, e.time, e.utc);
    push_dates(out, "RDATE", &e.rdates, e.time, e.utc);
    {
        let mut f = Folder::new(out);
        f.push_raw_ascii_nocrlf("SUMMARY:"); f.push_escaped(&e.title); f.finish();
    }
    if !e.location.is_empty() {
        let mut f = Folder::new(out);
        f.push_raw_ascii_nocrlf("LOCATION:"); f.push_escaped(&e.location); f.finish();
    }
    if !e.description.is_empty() {
        let mut f = Folder::new(out);
        f.push_raw_ascii_nocrlf("DESCRIPTION:"); f.push_escaped(&e.description); f.finish();
    }
    if e.sequence != 0 {
        let mut f = Folder::new(out);
        f.push_raw_ascii_nocrlf("SEQUENCE:"); f.push_u32(e.sequence); f.finish();
    }
    if !e.organizer.is_empty() {
        let mut f = Folder::new(out);
        f.push_raw_ascii_nocrlf("ORGANIZER:"); f.push_str(&e.organizer); f.finish();
    }
    for a in &e.attendees {
        let mut f = Folder::new(out);
        f.push_raw_ascii_nocrlf("ATTENDEE");
        if !a.name.is_empty() {
            f.push_raw_ascii_nocrlf(";CN=\"");
            f.push_no_quotes(&a.name);
            f.push_raw_ascii_nocrlf("\"");
        }
        f.push_raw_ascii_nocrlf(";PARTSTAT=");
        f.push_raw_ascii_nocrlf(a.partstat.as_str());
        if a.rsvp { f.push_raw_ascii_nocrlf(";RSVP=TRUE"); }
        f.push_raw_ascii_nocrlf(":");
        f.push_str(&a.address);
        f.finish();
    }
    for m in &e.alarms {
        out.push_str("BEGIN:VALARM\r\nACTION:DISPLAY\r\n");
        let mut f = Folder::new(out);
        f.push_raw_ascii_nocrlf("DESCRIPTION:"); f.push_escaped(&e.title); f.finish();
        let mut f = Folder::new(out);
        f.push_raw_ascii_nocrlf(if *m >= 0 { "TRIGGER:-PT" } else { "TRIGGER:PT" });
        f.push_u32(m.unsigned_abs());
        f.push_raw_ascii_nocrlf("M");
        f.finish();
        out.push_str("END:VALARM\r\n");
    }
    out.push_str("END:VEVENT\r\n");
}

/// A whole iCalendar file holding `events`, with METHOD when given.
pub fn export<'a>(events: impl IntoIterator<Item = &'a Event>, method: Option<&str>, dtstamp: &str) -> String {
    let iter = events.into_iter();
    let mut out = String::with_capacity(64 + iter.size_hint().0.saturating_mul(256));
    out.push_str("BEGIN:VCALENDAR\r\nVERSION:2.0\r\nPRODID:-//SexOS//Date//EN\r\n");
    if let Some(m) = method {
        let mut f = Folder::new(&mut out);
        f.push_raw_ascii_nocrlf("METHOD:"); f.push_str(m); f.finish();
    }
    for e in iter { write_event(&mut out, e, dtstamp); }
    out.push_str("END:VCALENDAR\r\n");
    out
}

/// The answer to an invitation (METHOD:REPLY): the event's identity and my attendee
/// line only, for the mail program to send to the organizer.
pub fn reply(e: &Event, me: &[&str], dtstamp: &str) -> Option<String> {
    let i = e.my_attendee(me)?;
    let mut answer = Event { attendees: alloc::vec![e.attendees[i].clone()], alarms: Vec::new(), description: String::new(), ..e.clone() };
    answer.attendees[0].rsvp = false;
    Some(export([&answer], Some("REPLY"), dtstamp))
}

#[cfg(test)]
mod perf_edge_tests {
    use super::{export, find_byte, import, parse_when, split_line, unescape};
    use alloc::string::String;
    use alloc::vec;

    #[test]
    fn find_byte_borrow_pairs_and_ics_edge_cases() {
        for needle in 0u8..=255 {
            let pair = needle ^ 1;
            for len in 0..72 {
                let mut buf = vec![needle.wrapping_add(29); len];
                assert_eq!(find_byte(&buf, needle), None);
                if len >= 2 {
                    for pos in 0..len - 1 {
                        buf[pos] = pair;
                        buf[pos + 1] = needle.wrapping_add(11);
                        assert_eq!(find_byte(&buf, needle), None);
                        buf[pos + 1] = needle;
                        assert_eq!(find_byte(&buf, needle), Some(pos + 1));
                        buf[pos] = needle.wrapping_add(29);
                        buf[pos + 1] = needle.wrapping_add(29);
                    }
                }
            }
        }
        assert_eq!(unescape("no-escape-here"), "no-escape-here");
        assert_eq!(unescape("a\\nb\\Nc\\,d\\;e\\\\f\\"), "a\nb\nc,d;e\\f");
        assert_eq!(parse_when("20260316T093000Z").unwrap().minute, Some(570));
        assert_eq!(parse_when("20260316T093000X"), None);
        assert_eq!(parse_when("2026\u{e9}316"), None);
        let (n, p, v) = split_line("attendee;cn=\"A; B: C\";partstat=accepted;empty=\"\":mailto:a@b").unwrap();
        assert_eq!(n, "ATTENDEE");
        assert_eq!(p[0], (String::from("CN"), String::from("A; B: C")));
        assert_eq!(p[1], (String::from("PARTSTAT"), String::from("accepted")));
        assert_eq!(p[2], (String::from("EMPTY"), String::new()));
        assert_eq!(v, "mailto:a@b");
        let mut ev = import("BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\nDTSTART:20260316T090000Z\r\nSUMMARY:Ok\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n").unwrap();
        ev[0].uid = String::from("id\r\nINJECTED:1");
        ev[0].attendees.push(crate::Attendee { address: String::from("a@b"), name: String::from("A\"B\r\nX"), partstat: crate::PartStat::Accepted, rsvp: true });
        let out = export(&ev, None, "20260316T000000Z");
        assert!(!out.contains("\r\nINJECTED:"));
        assert!(!out.contains("\r\nX"));
        assert!(out.contains("CN=\"ABX\""));
    }
}
