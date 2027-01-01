// SPDX-License-Identifier: GPL-3.0-only
//! Parity tests, adversarial edge-case coverage, and paired baseline-vs-optimized
//! microbenchmarks for `sex_js::es_stdlib`.

use core::cmp::Ordering;
use core::hint::black_box;
use sex_js::es_stdlib::{
    array_filter, array_flat, array_flat_map, array_includes, array_slice, array_sort,
    array_sort_default, array_splice, atob, base64_decode, base64_encode, btoa, define_property,
    form_urlencoded_decode, form_urlencoded_encode, format_js_number, json_parse,
    json_parse_with_reviver, json_stringify, json_stringify_heap, json_stringify_with_replacer,
    object_assign, object_entries, object_from_entries, object_keys, object_values, percent_decode,
    percent_encode, str_at, str_char_code_at, str_code_point_at, str_ends_with, str_includes,
    str_pad_end, str_pad_start, str_replace_all, str_slice, str_split, str_starts_with,
    str_substring, str_trim, str_trim_end, str_trim_start, str_utf16_len, structured_clone,
    structured_clone_heap, HeapRef, HeapVal, JsDate, JsError, JsHeap, JsObject, JsVal,
    PropertyDescriptor, TextDecoder, TextEncoder, Url, UrlSearchParams, MAX_DATE_MS,
    MAX_JSON_DEPTH,
};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

// ============================================================================
// Embedded Verbatim `origin/master` Baseline Implementations for Live Parity
// & Paired Speedup Benchmarks (No Hardcoded Float Hash Literals)
// ============================================================================

mod baseline {
    use super::*;

    fn push_indent(out: &mut String, gap: &str, depth: usize) {
        for _ in 0..depth {
            out.push_str(gap);
        }
    }

    pub fn write_json_escaped_string(s: &str, out: &mut String) {
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\u{0008}' => out.push_str("\\b"),
                '\u{000C}' => out.push_str("\\f"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    out.push_str(&format!("\\u{:04x}", c as u32));
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    pub fn json_stringify(val: &JsVal, space: Option<&str>) -> Result<Option<String>, JsError> {
        json_stringify_with_replacer::<fn(&str, &JsVal) -> JsVal>(val, None, space)
    }

    pub fn json_stringify_with_replacer<F>(
        val: &JsVal,
        mut replacer: Option<F>,
        space: Option<&str>,
    ) -> Result<Option<String>, JsError>
    where
        F: FnMut(&str, &JsVal) -> JsVal,
    {
        let gap: String = space
            .map(|s| s.chars().take(10).collect())
            .unwrap_or_default();
        let mut active_ids = BTreeSet::new();
        let root_val = match replacer.as_mut() {
            Some(f) => f("", val),
            None => val.clone(),
        };
        let mut out = String::new();
        let written = stringify_val(
            &root_val,
            &mut replacer,
            &gap,
            0,
            &mut active_ids,
            &mut out,
        )?;
        if written {
            Ok(Some(out))
        } else {
            Ok(None)
        }
    }

    fn stringify_val<F>(
        val: &JsVal,
        replacer: &mut Option<F>,
        gap: &str,
        depth: usize,
        active_ids: &mut BTreeSet<u64>,
        out: &mut String,
    ) -> Result<bool, JsError>
    where
        F: FnMut(&str, &JsVal) -> JsVal,
    {
        if depth > MAX_JSON_DEPTH {
            return Err(JsError::RangeError(String::from(
                "Maximum JSON serialization depth exceeded",
            )));
        }
        match val {
            JsVal::Undefined | JsVal::Symbol(_, _) => Ok(false),
            JsVal::Null => {
                out.push_str("null");
                Ok(true)
            }
            JsVal::Bool(true) => {
                out.push_str("true");
                Ok(true)
            }
            JsVal::Bool(false) => {
                out.push_str("false");
                Ok(true)
            }
            JsVal::Number(n) => {
                if n.is_finite() {
                    out.push_str(&format_js_number(*n));
                } else {
                    out.push_str("null");
                }
                Ok(true)
            }
            JsVal::BigInt(_) => Err(JsError::TypeError(String::from(
                "Do not know how to serialize a BigInt",
            ))),
            JsVal::Str(s) => {
                write_json_escaped_string(s, out);
                Ok(true)
            }
            JsVal::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return Ok(true);
                }
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if !gap.is_empty() {
                        out.push('\n');
                        push_indent(out, gap, depth + 1);
                    }
                    let key_str = format!("{}", i);
                    let replaced;
                    let effective = match replacer.as_mut() {
                        Some(f) => {
                            replaced = f(&key_str, item);
                            &replaced
                        }
                        None => item,
                    };
                    let mut elem_buf = String::new();
                    if stringify_val(
                        effective,
                        replacer,
                        gap,
                        depth + 1,
                        active_ids,
                        &mut elem_buf,
                    )? {
                        out.push_str(&elem_buf);
                    } else {
                        out.push_str("null");
                    }
                }
                if !gap.is_empty() {
                    out.push('\n');
                    push_indent(out, gap, depth);
                }
                out.push(']');
                Ok(true)
            }
            JsVal::Object(obj) => {
                if obj.id != 0 && !active_ids.insert(obj.id) {
                    return Err(JsError::TypeError(String::from(
                        "Converting circular structure to JSON",
                    )));
                }
                let mut entries_out: Vec<(String, String)> = Vec::new();
                for (k, v) in object_entries(obj) {
                    let replaced;
                    let effective = match replacer.as_mut() {
                        Some(f) => {
                            replaced = f(&k, &v);
                            &replaced
                        }
                        None => &v,
                    };
                    let mut val_buf = String::new();
                    if stringify_val(
                        effective,
                        replacer,
                        gap,
                        depth + 1,
                        active_ids,
                        &mut val_buf,
                    )? {
                        entries_out.push((k, val_buf));
                    }
                }
                if obj.id != 0 {
                    active_ids.remove(&obj.id);
                }
                if entries_out.is_empty() {
                    out.push_str("{}");
                    return Ok(true);
                }
                out.push('{');
                for (i, (k, v_json)) in entries_out.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if !gap.is_empty() {
                        out.push('\n');
                        push_indent(out, gap, depth + 1);
                    }
                    write_json_escaped_string(k, out);
                    out.push(':');
                    if !gap.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(v_json);
                }
                if !gap.is_empty() {
                    out.push('\n');
                    push_indent(out, gap, depth);
                }
                out.push('}');
                Ok(true)
            }
        }
    }

    pub fn json_stringify_heap(
        heap: &JsHeap,
        root: HeapRef,
        space: Option<&str>,
    ) -> Result<Option<String>, JsError> {
        let gap: String = space
            .map(|s| s.chars().take(10).collect())
            .unwrap_or_default();
        let mut active = BTreeSet::new();
        let mut out = String::new();
        let written = stringify_heap_val(heap, &HeapVal::Ref(root), &gap, 0, &mut active, &mut out)?;
        if written {
            Ok(Some(out))
        } else {
            Ok(None)
        }
    }

    fn stringify_heap_val(
        heap: &JsHeap,
        val: &HeapVal,
        gap: &str,
        depth: usize,
        active: &mut BTreeSet<HeapRef>,
        out: &mut String,
    ) -> Result<bool, JsError> {
        if depth > MAX_JSON_DEPTH {
            return Err(JsError::RangeError(String::from(
                "Maximum JSON serialization depth exceeded",
            )));
        }
        match val {
            HeapVal::Undefined | HeapVal::Symbol(_, _) => Ok(false),
            HeapVal::Null => {
                out.push_str("null");
                Ok(true)
            }
            HeapVal::Bool(true) => {
                out.push_str("true");
                Ok(true)
            }
            HeapVal::Bool(false) => {
                out.push_str("false");
                Ok(true)
            }
            HeapVal::Number(n) => {
                if n.is_finite() {
                    out.push_str(&format_js_number(*n));
                } else {
                    out.push_str("null");
                }
                Ok(true)
            }
            HeapVal::BigInt(_) => Err(JsError::TypeError(String::from(
                "Do not know how to serialize a BigInt",
            ))),
            HeapVal::Str(s) => {
                write_json_escaped_string(s, out);
                Ok(true)
            }
            HeapVal::Ref(r) => {
                if !active.insert(*r) {
                    return Err(JsError::TypeError(String::from(
                        "Converting circular structure to JSON",
                    )));
                }
                let node = heap
                    .get(*r)
                    .ok_or_else(|| JsError::TypeError(String::from("Dangling HeapRef")))?;
                let res = stringify_heap_val(heap, node, gap, depth, active, out);
                active.remove(r);
                res
            }
            HeapVal::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return Ok(true);
                }
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if !gap.is_empty() {
                        out.push('\n');
                        push_indent(out, gap, depth + 1);
                    }
                    let mut buf = String::new();
                    if stringify_heap_val(heap, item, gap, depth + 1, active, &mut buf)? {
                        out.push_str(&buf);
                    } else {
                        out.push_str("null");
                    }
                }
                if !gap.is_empty() {
                    out.push('\n');
                    push_indent(out, gap, depth);
                }
                out.push(']');
                Ok(true)
            }
            HeapVal::Object(entries) => {
                let mut rendered = Vec::new();
                for (k, v) in entries {
                    let mut buf = String::new();
                    if stringify_heap_val(heap, v, gap, depth + 1, active, &mut buf)? {
                        rendered.push((k.as_str(), buf));
                    }
                }
                if rendered.is_empty() {
                    out.push_str("{}");
                    return Ok(true);
                }
                out.push('{');
                for (i, (k, v_json)) in rendered.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if !gap.is_empty() {
                        out.push('\n');
                        push_indent(out, gap, depth + 1);
                    }
                    write_json_escaped_string(k, out);
                    out.push(':');
                    if !gap.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(v_json);
                }
                if !gap.is_empty() {
                    out.push('\n');
                    push_indent(out, gap, depth);
                }
                out.push('}');
                Ok(true)
            }
        }
    }

    // Verbatim origin/master TimSort (clone-heavy merge)
    const TIMSORT_MIN_MERGE: usize = 32;

    fn timsort_min_run(mut n: usize) -> usize {
        let mut r = 0usize;
        while n >= TIMSORT_MIN_MERGE {
            r |= n & 1;
            n >>= 1;
        }
        n + r
    }

    #[derive(Clone, Copy)]
    struct Run {
        start: usize,
        len: usize,
    }

    pub fn timsort<T: Clone, F: FnMut(&T, &T) -> Ordering>(slice: &mut [T], cmp: &mut F) {
        let n = slice.len();
        if n < 2 {
            return;
        }
        if n < TIMSORT_MIN_MERGE {
            let init_run = count_run(slice, 0, n, cmp);
            bin_insert(slice, 0, n, init_run, cmp);
            return;
        }
        let min_run = timsort_min_run(n);
        let mut runs: Vec<Run> = Vec::new();
        let mut lo = 0usize;
        let mut remaining = n;
        while remaining > 0 {
            let mut run_len = count_run(slice, lo, n, cmp);
            if run_len < min_run {
                let force = remaining.min(min_run);
                bin_insert(slice, lo, lo + force, lo + run_len, cmp);
                run_len = force;
            }
            runs.push(Run {
                start: lo,
                len: run_len,
            });
            merge_collapse(slice, &mut runs, cmp);
            lo += run_len;
            remaining -= run_len;
        }
        while runs.len() > 1 {
            let mut idx = runs.len() - 2;
            if idx > 0 && runs[idx - 1].len < runs[idx + 1].len {
                idx -= 1;
            }
            merge_at(slice, &mut runs, idx, cmp);
        }
    }

    fn count_run<T, F: FnMut(&T, &T) -> Ordering>(
        slice: &mut [T],
        lo: usize,
        hi: usize,
        cmp: &mut F,
    ) -> usize {
        let mut run_hi = lo + 1;
        if run_hi == hi {
            return 1;
        }
        if cmp(&slice[run_hi], &slice[lo]) == Ordering::Less {
            run_hi += 1;
            while run_hi < hi && cmp(&slice[run_hi], &slice[run_hi - 1]) == Ordering::Less {
                run_hi += 1;
            }
            slice[lo..run_hi].reverse();
        } else {
            run_hi += 1;
            while run_hi < hi && cmp(&slice[run_hi], &slice[run_hi - 1]) != Ordering::Less {
                run_hi += 1;
            }
        }
        run_hi - lo
    }

    fn bin_insert<T, F: FnMut(&T, &T) -> Ordering>(
        slice: &mut [T],
        lo: usize,
        hi: usize,
        mut start: usize,
        cmp: &mut F,
    ) {
        if start == lo {
            start += 1;
        }
        for i in start..hi {
            let mut left = lo;
            let mut right = i;
            while left < right {
                let mid = left + (right - left) / 2;
                if cmp(&slice[i], &slice[mid]) == Ordering::Less {
                    right = mid;
                } else {
                    left = mid + 1;
                }
            }
            slice[left..=i].rotate_right(1);
        }
    }

    fn merge_collapse<T: Clone, F: FnMut(&T, &T) -> Ordering>(
        slice: &mut [T],
        runs: &mut Vec<Run>,
        cmp: &mut F,
    ) {
        while runs.len() > 1 {
            let mut n = runs.len() - 2;
            let cond1 = n > 0 && runs[n - 1].len <= runs[n].len + runs[n + 1].len;
            let cond2 = n > 1 && runs[n - 2].len <= runs[n - 1].len + runs[n].len;
            if cond1 || cond2 {
                if runs[n - 1].len < runs[n + 1].len {
                    n -= 1;
                }
                merge_at(slice, runs, n, cmp);
            } else if runs[n].len <= runs[n + 1].len {
                merge_at(slice, runs, n, cmp);
            } else {
                break;
            }
        }
    }

    fn merge_at<T: Clone, F: FnMut(&T, &T) -> Ordering>(
        slice: &mut [T],
        runs: &mut Vec<Run>,
        i: usize,
        cmp: &mut F,
    ) {
        let r1 = runs[i];
        let r2 = runs[i + 1];
        runs[i] = Run {
            start: r1.start,
            len: r1.len + r2.len,
        };
        runs.remove(i + 1);
        let mid = r1.start + r1.len;
        let end = mid + r2.len;
        if r1.len <= r2.len {
            let left_buf: Vec<T> = slice[r1.start..mid].to_vec();
            let mut li = 0usize;
            let mut ri = mid;
            let mut dst = r1.start;
            while li < left_buf.len() && ri < end {
                if cmp(&slice[ri], &left_buf[li]) == Ordering::Less {
                    slice[dst] = slice[ri].clone();
                    ri += 1;
                } else {
                    slice[dst] = left_buf[li].clone();
                    li += 1;
                }
                dst += 1;
            }
            while li < left_buf.len() {
                slice[dst] = left_buf[li].clone();
                li += 1;
                dst += 1;
            }
        } else {
            let right_buf: Vec<T> = slice[mid..end].to_vec();
            let mut li = mid;
            let mut ri = right_buf.len();
            let mut dst = end;
            while li > r1.start && ri > 0 {
                dst -= 1;
                if cmp(&right_buf[ri - 1], &slice[li - 1]) == Ordering::Less {
                    li -= 1;
                    slice[dst] = slice[li].clone();
                } else {
                    ri -= 1;
                    slice[dst] = right_buf[ri].clone();
                }
            }
            while ri > 0 {
                dst -= 1;
                ri -= 1;
                slice[dst] = right_buf[ri].clone();
            }
        }
    }

    // Verbatim origin/master String UTF-16 methods
    fn resolve_index_safe(index: isize, len: usize) -> usize {
        if index < 0 {
            len.saturating_sub(index.unsigned_abs())
        } else {
            (index as usize).min(len)
        }
    }

    fn utf16_slice_to_string(units: &[u16]) -> String {
        char::decode_utf16(units.iter().copied())
            .map(|r| r.unwrap_or('\u{FFFD}'))
            .collect()
    }

    pub fn str_utf16_len(s: &str) -> usize {
        s.encode_utf16().count()
    }

    pub fn str_char_code_at(s: &str, index: usize) -> Option<u16> {
        s.encode_utf16().nth(index)
    }

    pub fn str_code_point_at(s: &str, index: usize) -> Option<u32> {
        let mut pos = 0usize;
        for ch in s.chars() {
            let len16 = ch.len_utf16();
            if index == pos {
                return Some(ch as u32);
            }
            if len16 == 2 && index == pos + 1 {
                let mut buf = [0u16; 2];
                ch.encode_utf16(&mut buf);
                return Some(buf[1] as u32);
            }
            pos += len16;
        }
        None
    }

    pub fn str_slice(s: &str, start: isize, end: Option<isize>) -> String {
        let units: Vec<u16> = s.encode_utf16().collect();
        let len = units.len();
        let from = resolve_index_safe(start, len);
        let to = end.map_or(len, |e| resolve_index_safe(e, len));
        if from >= to {
            return String::new();
        }
        utf16_slice_to_string(&units[from..to])
    }

    pub fn str_substring(s: &str, start: isize, end: Option<isize>) -> String {
        let units: Vec<u16> = s.encode_utf16().collect();
        let len = units.len();
        let a = if start < 0 {
            0
        } else {
            (start as usize).min(len)
        };
        let b = match end {
            None => len,
            Some(e) if e < 0 => 0,
            Some(e) => (e as usize).min(len),
        };
        let (from, to) = if a <= b { (a, b) } else { (b, a) };
        utf16_slice_to_string(&units[from..to])
    }

    pub fn str_at(s: &str, index: isize) -> Option<String> {
        let units: Vec<u16> = s.encode_utf16().collect();
        let len = units.len() as isize;
        let resolved = if index < 0 {
            len.checked_add(index)?
        } else {
            index
        };
        if resolved < 0 || resolved >= len {
            return None;
        }
        let idx = resolved as usize;
        Some(utf16_slice_to_string(&units[idx..idx + 1]))
    }

    pub fn str_split_empty(s: &str, limit: Option<usize>) -> Vec<String> {
        let lim = limit.unwrap_or(usize::MAX);
        if lim == 0 {
            return Vec::new();
        }
        let units: Vec<u16> = s.encode_utf16().collect();
        units
            .into_iter()
            .take(lim)
            .map(|u| utf16_slice_to_string(&[u]))
            .collect()
    }

    pub fn str_pad_start(s: &str, target_len: usize, pad_str: &str) -> String {
        let cur_len = str_utf16_len(s);
        if target_len <= cur_len || pad_str.is_empty() {
            return String::from(s);
        }
        let fill_len = target_len - cur_len;
        let pad_units: Vec<u16> = pad_str.encode_utf16().collect();
        let mut prefix_units = Vec::with_capacity(fill_len);
        for i in 0..fill_len {
            prefix_units.push(pad_units[i % pad_units.len()]);
        }
        let mut out = utf16_slice_to_string(&prefix_units);
        out.push_str(s);
        out
    }

    pub fn str_pad_end(s: &str, target_len: usize, pad_str: &str) -> String {
        let cur_len = str_utf16_len(s);
        if target_len <= cur_len || pad_str.is_empty() {
            return String::from(s);
        }
        let fill_len = target_len - cur_len;
        let pad_units: Vec<u16> = pad_str.encode_utf16().collect();
        let mut suffix_units = Vec::with_capacity(fill_len);
        for i in 0..fill_len {
            suffix_units.push(pad_units[i % pad_units.len()]);
        }
        let mut out = String::from(s);
        out.push_str(&utf16_slice_to_string(&suffix_units));
        out
    }

    pub fn str_starts_with(s: &str, search: &str, position: usize) -> bool {
        let hay: Vec<u16> = s.encode_utf16().collect();
        let needle: Vec<u16> = search.encode_utf16().collect();
        let start = position.min(hay.len());
        if needle.len() > hay.len().saturating_sub(start) {
            return false;
        }
        hay[start..start + needle.len()] == needle[..]
    }

    pub fn str_ends_with(s: &str, search: &str, end_position: Option<usize>) -> bool {
        let hay: Vec<u16> = s.encode_utf16().collect();
        let needle: Vec<u16> = search.encode_utf16().collect();
        let end = end_position.map_or(hay.len(), |e| e.min(hay.len()));
        if needle.len() > end {
            return false;
        }
        hay[end - needle.len()..end] == needle[..]
    }

    pub fn str_includes(s: &str, search: &str, position: usize) -> bool {
        let hay: Vec<u16> = s.encode_utf16().collect();
        let needle: Vec<u16> = search.encode_utf16().collect();
        let start = position.min(hay.len());
        if needle.is_empty() {
            return true;
        }
        if needle.len() > hay.len().saturating_sub(start) {
            return false;
        }
        hay[start..].windows(needle.len()).any(|w| w == needle.as_slice())
    }

    // Verbatim origin/master TextDecoder & TextEncoder::encode_into
    pub fn text_decoder_decode(
        input: &[u8],
        fatal: bool,
        ignore_bom: bool,
    ) -> Result<String, JsError> {
        let bytes = if !ignore_bom && input.starts_with(&[0xEF, 0xBB, 0xBF]) {
            &input[3..]
        } else {
            input
        };
        let mut out = String::with_capacity(bytes.len());
        let mut i = 0usize;
        while i < bytes.len() {
            let b0 = bytes[i];
            if b0 <= 0x7F {
                out.push(b0 as char);
                i += 1;
            } else if (0xC2..=0xDF).contains(&b0) {
                if i + 1 < bytes.len() && (0x80..=0xBF).contains(&bytes[i + 1]) {
                    let cp = (((b0 & 0x1F) as u32) << 6) | ((bytes[i + 1] & 0x3F) as u32);
                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                    i += 2;
                } else {
                    if fatal {
                        return Err(JsError::TypeError(String::from(
                            "The encoded data was not valid UTF-8",
                        )));
                    }
                    out.push('\u{FFFD}');
                    i += 1;
                }
            } else if (0xE0..=0xEF).contains(&b0) {
                let lower = if b0 == 0xE0 { 0xA0 } else { 0x80 };
                let upper = if b0 == 0xED { 0x9F } else { 0xBF };
                if i + 2 < bytes.len()
                    && (lower..=upper).contains(&bytes[i + 1])
                    && (0x80..=0xBF).contains(&bytes[i + 2])
                {
                    let cp = (((b0 & 0x0F) as u32) << 12)
                        | (((bytes[i + 1] & 0x3F) as u32) << 6)
                        | ((bytes[i + 2] & 0x3F) as u32);
                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                    i += 3;
                } else {
                    if fatal {
                        return Err(JsError::TypeError(String::from(
                            "The encoded data was not valid UTF-8",
                        )));
                    }
                    out.push('\u{FFFD}');
                    if i + 1 < bytes.len() && (lower..=upper).contains(&bytes[i + 1]) {
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
            } else if (0xF0..=0xF4).contains(&b0) {
                let lower = if b0 == 0xF0 { 0x90 } else { 0x80 };
                let upper = if b0 == 0xF4 { 0x8F } else { 0xBF };
                if i + 3 < bytes.len()
                    && (lower..=upper).contains(&bytes[i + 1])
                    && (0x80..=0xBF).contains(&bytes[i + 2])
                    && (0x80..=0xBF).contains(&bytes[i + 3])
                {
                    let cp = (((b0 & 0x07) as u32) << 18)
                        | (((bytes[i + 1] & 0x3F) as u32) << 12)
                        | (((bytes[i + 2] & 0x3F) as u32) << 6)
                        | ((bytes[i + 3] & 0x3F) as u32);
                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                    i += 4;
                } else {
                    if fatal {
                        return Err(JsError::TypeError(String::from(
                            "The encoded data was not valid UTF-8",
                        )));
                    }
                    out.push('\u{FFFD}');
                    if i + 1 < bytes.len() && (lower..=upper).contains(&bytes[i + 1]) {
                        if i + 2 < bytes.len() && (0x80..=0xBF).contains(&bytes[i + 2]) {
                            i += 3;
                        } else {
                            i += 2;
                        }
                    } else {
                        i += 1;
                    }
                }
            } else {
                if fatal {
                    return Err(JsError::TypeError(String::from(
                        "The encoded data was not valid UTF-8",
                    )));
                }
                out.push('\u{FFFD}');
                i += 1;
            }
        }
        Ok(out)
    }

    pub fn text_encoder_encode_into(input: &str, dest: &mut [u8]) -> (usize, usize) {
        let mut read_u16 = 0usize;
        let mut written = 0usize;
        let mut buf = [0u8; 4];
        for ch in input.chars() {
            let encoded = ch.encode_utf8(&mut buf);
            if written + encoded.len() > dest.len() {
                break;
            }
            dest[written..written + encoded.len()].copy_from_slice(encoded.as_bytes());
            written += encoded.len();
            read_u16 += ch.len_utf16();
        }
        (read_u16, written)
    }

    // Verbatim origin/master base64_decode
    fn decode_b64_char(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    pub fn base64_decode(input: &str) -> Result<Vec<u8>, JsError> {
        let cleaned: Vec<u8> = input
            .bytes()
            .filter(|b| !matches!(b, b'\t' | b'\n' | b'\x0C' | b'\r' | b' '))
            .collect();
        if cleaned.is_empty() {
            return Ok(Vec::new());
        }
        if cleaned.len() % 4 == 1 {
            return Err(JsError::RangeError(String::from(
                "Invalid Base64 string length",
            )));
        }
        let pad_count = cleaned.iter().rev().take_while(|&&b| b == b'=').count();
        if pad_count > 2 {
            return Err(JsError::RangeError(String::from("Excessive Base64 padding")));
        }
        if pad_count > 0 && cleaned.len() % 4 != 0 {
            return Err(JsError::RangeError(String::from(
                "Misaligned Base64 padding",
            )));
        }
        let data = &cleaned[..cleaned.len() - pad_count];
        if data.contains(&b'=') {
            return Err(JsError::RangeError(String::from(
                "Unexpected '=' inside Base64 payload",
            )));
        }
        let mut out = Vec::with_capacity((data.len() * 3) / 4);
        let mut buf = 0u32;
        let mut bits = 0u32;
        for &b in data {
            let val = decode_b64_char(b).ok_or_else(|| {
                JsError::RangeError(format!("Invalid Base64 character '{}'", b as char))
            })?;
            buf = (buf << 6) | (val as u32);
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push(((buf >> bits) & 0xFF) as u8);
            }
        }
        if bits > 0 && (buf & ((1u32 << bits) - 1)) != 0 {
            return Err(JsError::RangeError(String::from(
                "Non-zero trailing bits in Base64 input",
            )));
        }
        Ok(out)
    }

    // Verbatim origin/master percent_encode & form_urlencoded_encode
    pub fn percent_encode(input: &str) -> String {
        let mut out = String::with_capacity(input.len());
        for &b in input.as_bytes() {
            if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
                out.push(b as char);
            } else {
                out.push_str(&format!("%{:02X}", b));
            }
        }
        out
    }

    pub fn form_urlencoded_encode(input: &str) -> String {
        let mut out = String::with_capacity(input.len());
        for &b in input.as_bytes() {
            if b == b' ' {
                out.push('+');
            } else if b.is_ascii_alphanumeric() || matches!(b, b'*' | b'-' | b'.' | b'_') {
                out.push(b as char);
            } else {
                out.push_str(&format!("%{:02X}", b));
            }
        }
        out
    }

    // Verbatim origin/master JsDate::to_iso_string
    pub fn to_iso_string(d: JsDate) -> Result<String, JsError> {
        let p = d
            .utc_parts()
            .ok_or_else(|| JsError::RangeError(String::from("Invalid time value")))?;
        let year_str = if (0..=9999).contains(&p.year) {
            format!("{:04}", p.year)
        } else if p.year < 0 {
            format!("-{:06}", -p.year)
        } else {
            format!("+{:06}", p.year)
        };
        Ok(format!(
            "{}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
            year_str, p.month, p.day, p.hour, p.minute, p.second, p.millisecond
        ))
    }

    // Verbatim origin/master structured_clone_heap (BTreeMap memo)
    pub fn structured_clone_heap(
        src: &JsHeap,
        root: HeapRef,
    ) -> Result<(JsHeap, HeapRef), JsError> {
        let mut dst = JsHeap::new();
        let mut memo: BTreeMap<HeapRef, HeapRef> = BTreeMap::new();
        let cloned_root = clone_heap_ref(src, root, &mut dst, &mut memo)?;
        Ok((dst, cloned_root))
    }

    fn clone_heap_ref(
        src: &JsHeap,
        r: HeapRef,
        dst: &mut JsHeap,
        memo: &mut BTreeMap<HeapRef, HeapRef>,
    ) -> Result<HeapRef, JsError> {
        if let Some(&existing) = memo.get(&r) {
            return Ok(existing);
        }
        let node = src
            .get(r)
            .ok_or_else(|| JsError::DataCloneError(String::from("Dangling HeapRef")))?;
        let new_ref = dst.alloc(HeapVal::Undefined);
        memo.insert(r, new_ref);
        let cloned_val = clone_heap_val(src, node, dst, memo)?;
        if let Some(slot) = dst.get_mut(new_ref) {
            *slot = cloned_val;
        }
        Ok(new_ref)
    }

    fn clone_heap_val(
        src: &JsHeap,
        val: &HeapVal,
        dst: &mut JsHeap,
        memo: &mut BTreeMap<HeapRef, HeapRef>,
    ) -> Result<HeapVal, JsError> {
        match val {
            HeapVal::Undefined => Ok(HeapVal::Undefined),
            HeapVal::Null => Ok(HeapVal::Null),
            HeapVal::Bool(b) => Ok(HeapVal::Bool(*b)),
            HeapVal::Number(n) => Ok(HeapVal::Number(*n)),
            HeapVal::BigInt(n) => Ok(HeapVal::BigInt(*n)),
            HeapVal::Str(s) => Ok(HeapVal::Str(s.clone())),
            HeapVal::Symbol(_, _) => Err(JsError::DataCloneError(String::from(
                "Symbol could not be cloned",
            ))),
            HeapVal::Ref(target) => Ok(HeapVal::Ref(clone_heap_ref(src, *target, dst, memo)?)),
            HeapVal::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(clone_heap_val(src, item, dst, memo)?);
                }
                Ok(HeapVal::Array(out))
            }
            HeapVal::Object(entries) => {
                let mut out = Vec::with_capacity(entries.len());
                for (k, v) in entries {
                    out.push((k.clone(), clone_heap_val(src, v, dst, memo)?));
                }
                Ok(HeapVal::Object(out))
            }
        }
    }
}

// ============================================================================
// Deterministic Workload Builders
// ============================================================================

fn build_64kb_json_object() -> String {
    let mut s = String::with_capacity(72 * 1024);
    s.push('{');
    for i in 0..1_000usize {
        if i > 0 {
            s.push(',');
        }
        let key_idx = (i * 37 + 13) % 1_000;
        s.push_str(&format!("\"field_{key_idx:04}\":"));
        if i % 5 == 0 {
            s.push_str(&format!(
                "[{i},\"café\\titem_{i:04}\\n東京\\uD83D\\uDE00\",true,null,-{}.25]",
                i % 97
            ));
        } else if i % 3 == 0 {
            s.push_str(&format!(
                "\"val_{i:04}_résumé_\\\"quoted\\\"_\\\\path\\\\_🚀_end\""
            ));
        } else {
            s.push_str(&format!(
                "\"payload_{i:04}_αβγδ_日本語_kaleidoscope_data\""
            ));
        }
    }
    s.push('}');
    s
}

fn build_64kb_unescaped_json_string() -> String {
    const TARGET_INNER_BYTES: usize = 65_536;
    let unit = "kaleidoscope_utf8_café_東京_αβγδ_0123456789_";
    let mut s = String::with_capacity(TARGET_INNER_BYTES + 64);
    s.push('"');
    while s.len() - 1 + unit.len() <= TARGET_INNER_BYTES {
        s.push_str(unit);
    }
    while s.len() - 1 < TARGET_INNER_BYTES {
        s.push('x');
    }
    s.push('"');
    assert_eq!(s.len(), TARGET_INNER_BYTES + 2);
    s
}

fn build_mixed_utf8_64kb() -> String {
    let unit = "kaleidoscope_café_東京_αβγδ_😀🚀_0123456789_hello_world_";
    let mut s = String::with_capacity(66 * 1024);
    while s.len() + unit.len() <= 65_536 {
        s.push_str(unit);
    }
    s.push_str("NEEDLE_END_🌐");
    s
}

fn build_mixed_sort_vec(count: usize) -> Vec<JsVal> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let r = next_u64();
        let val = match i % 10 {
            0 | 1 | 2 => JsVal::Number(((r % 600) as i64 - 200) as f64),
            3 => match r % 16 {
                0 => JsVal::Number(-0.0),
                1 => JsVal::Number(0.0),
                2 => JsVal::Number(f64::NAN),
                3 => JsVal::Number(f64::INFINITY),
                4 => JsVal::Number(f64::NEG_INFINITY),
                _ => JsVal::Number(((r % 10_000) as f64) * 0.125 - 500.0),
            },
            4 | 5 | 6 => match r % 12 {
                0 => JsVal::Str(format!("{}", (r % 50) as i64 - 10)),
                1 => JsVal::Str(String::from("true")),
                2 => JsVal::Str(String::from("false")),
                3 => JsVal::Str(String::from("null")),
                4 => JsVal::Str(format!("café_{:03}", r % 200)),
                5 => JsVal::Str(format!("😀_{:03}", r % 100)),
                6 => JsVal::Str(format!("\u{FFFD}_{:03}", r % 100)),
                _ => JsVal::Str(format!("str_{:04}_{:x}", r % 512, (r >> 16) % 256)),
            },
            7 => JsVal::Bool((r & 1) != 0),
            8 => JsVal::Null,
            _ => JsVal::Undefined,
        };
        out.push(val);
    }
    out
}

fn build_heap_dag(nodes: usize) -> (JsHeap, HeapRef) {
    let mut heap = JsHeap::new();
    let leaf = heap.alloc(HeapVal::Object(vec![
        (String::from("tag"), HeapVal::Str(String::from("shared_leaf_café"))),
        (String::from("count"), HeapVal::Number(42.0)),
        (String::from("skip"), HeapVal::Undefined),
    ]));
    let mut items = Vec::with_capacity(nodes);
    for i in 0..nodes {
        let obj = heap.alloc(HeapVal::Object(vec![
            (String::from("id"), HeapVal::Number(i as f64)),
            (
                String::from("label"),
                HeapVal::Str(format!("node_{i:04}_\"quoted\"\\path")),
            ),
            (String::from("shared"), HeapVal::Ref(leaf)),
            (
                String::from("arr"),
                HeapVal::Array(vec![
                    HeapVal::Number(i as f64),
                    HeapVal::Undefined,
                    HeapVal::Bool(i % 2 == 0),
                ]),
            ),
        ]));
        items.push(HeapVal::Ref(obj));
    }
    let root = heap.alloc(HeapVal::Array(items));
    (heap, root)
}

// ============================================================================
// Exact Parity & Adversarial Edge-Case Tests
// ============================================================================

#[test]
fn parity_json_parse_stringify_and_heap() {
    let payload = build_64kb_json_object();
    let parsed = json_parse(&payload).expect("valid 64KB JSON");

    // 1. Compact & pretty JSON.stringify exact parity vs origin/master baseline
    let opt_compact = json_stringify(&parsed, None).unwrap();
    let base_compact = baseline::json_stringify(&parsed, None).unwrap();
    assert_eq!(opt_compact, base_compact);

    let opt_pretty = json_stringify(&parsed, Some("  ")).unwrap();
    let base_pretty = baseline::json_stringify(&parsed, Some("  ")).unwrap();
    assert_eq!(opt_pretty, base_pretty);

    // Round-trip re-parse must equal original value
    let reparsed = json_parse(opt_compact.as_deref().unwrap()).unwrap();
    assert_eq!(reparsed, parsed);

    // 2. Adversarial JSON cases: -0.0, control chars 0x00..=0x1F, NaN/Inf, Undefined/Symbol skip,
    //    objects where all props are skipped, array indices ordering, depth limit, replacer.
    let mut edge = JsObject::new();
    edge.set("10", JsVal::Number(-0.0)).unwrap();
    edge.set("2", JsVal::Number(f64::NAN)).unwrap();
    edge.set("undef", JsVal::Undefined).unwrap();
    edge.set("sym", JsVal::Symbol(1, String::from("s"))).unwrap();
    edge.set("inf", JsVal::Number(f64::INFINITY)).unwrap();
    edge.set("ninf", JsVal::Number(f64::NEG_INFINITY)).unwrap();
    let mut ctrl_str = String::new();
    for b in 0x00u8..=0x25u8 {
        ctrl_str.push(b as char);
    }
    ctrl_str.push_str("\\\"café東京😀");
    edge.set("ctrl", JsVal::Str(ctrl_str)).unwrap();
    let mut all_skipped = JsObject::new();
    all_skipped.set("a", JsVal::Undefined).unwrap();
    all_skipped
        .set("b", JsVal::Symbol(2, String::from("drop")))
        .unwrap();
    edge.set("empty_after_skip", JsVal::Object(all_skipped))
        .unwrap();
    edge.set(
        "arr",
        JsVal::Array(vec![
            JsVal::Undefined,
            JsVal::Number(-0.0),
            JsVal::Symbol(3, String::from("x")),
            JsVal::Number(999_999_999_999_999.0),
            JsVal::Number(-999_999_999_999_999.0),
            JsVal::Number(1e20),
            JsVal::Number(0.125),
        ]),
    )
    .unwrap();
    let edge_val = JsVal::Object(edge);
    assert_eq!(
        json_stringify(&edge_val, None),
        baseline::json_stringify(&edge_val, None)
    );
    assert_eq!(
        json_stringify(&edge_val, Some("\t")),
        baseline::json_stringify(&edge_val, Some("\t"))
    );

    // Replacer parity
    let opt_rep = json_stringify_with_replacer(
        &edge_val,
        Some(|k: &str, v: &JsVal| {
            if k == "10" || k == "0" {
                JsVal::Undefined
            } else {
                v.clone()
            }
        }),
        Some("  "),
    );
    let base_rep = baseline::json_stringify_with_replacer(
        &edge_val,
        Some(|k: &str, v: &JsVal| {
            if k == "10" || k == "0" {
                JsVal::Undefined
            } else {
                v.clone()
            }
        }),
        Some("  "),
    );
    assert_eq!(opt_rep, base_rep);

    // Fast integer parse_number parity including -0.0 sign bit and boundary 15/16/17-digit numbers
    for num_lit in [
        "0",
        "-0",
        "1",
        "-1",
        "42",
        "-97",
        "999999999999999",
        "-999999999999999",
        "1000000000000000",
        "9007199254740992",
        "9007199254740993",
        "1e-308",
        "1.7976931348623157e308",
        "-0.0",
        "123.456e-7",
    ] {
        let JsVal::Number(got) = json_parse(num_lit).unwrap() else {
            panic!("expected number for {num_lit}");
        };
        let exp: f64 = num_lit.parse().unwrap();
        assert_eq!(
            got.to_bits(),
            exp.to_bits(),
            "f64 bit mismatch for literal {num_lit}"
        );
    }

    // Reviver parity on nested arrays & objects
    let rev = json_parse_with_reviver(r#"{"a":[1,2,3],"b":"ok"}"#, |k, v| {
        if k == "1" {
            JsVal::Number(99.0)
        } else {
            v
        }
    })
    .unwrap();
    let JsVal::Object(robj) = rev else {
        panic!("expected object");
    };
    assert_eq!(
        robj.get("a"),
        Some(&JsVal::Array(vec![
            JsVal::Number(1.0),
            JsVal::Number(99.0),
            JsVal::Number(3.0),
        ]))
    );

    // json_stringify_heap parity on shared DAG + all-skipped object + cycles
    let (dag_heap, dag_root) = build_heap_dag(32);
    assert_eq!(
        json_stringify_heap(&dag_heap, dag_root, None),
        baseline::json_stringify_heap(&dag_heap, dag_root, None)
    );
    assert_eq!(
        json_stringify_heap(&dag_heap, dag_root, Some("  ")),
        baseline::json_stringify_heap(&dag_heap, dag_root, Some("  "))
    );

    // Depth limit boundary parity (MAX_JSON_DEPTH nesting of arrays)
    let mut deep_ok = JsVal::Number(1.0);
    for _ in 0..MAX_JSON_DEPTH {
        deep_ok = JsVal::Array(vec![deep_ok]);
    }
    assert_eq!(
        json_stringify(&deep_ok, None),
        baseline::json_stringify(&deep_ok, None)
    );
    let deep_err = JsVal::Array(vec![deep_ok]);
    assert!(matches!(
        json_stringify(&deep_err, None),
        Err(JsError::RangeError(_))
    ));
}

#[test]
fn parity_string_utf16_methods_exhaustive() {
    let samples = [
        "",
        "hello world",
        "ASCII_0123456789_abcdefghijklmnop",
        "A😀B",
        "😀🚀",
        "café_東京_😀_🚀_\u{FFFD}_z",
        "𐐷𤭢aé東京",
    ];

    for &s in &samples {
        let len16 = baseline::str_utf16_len(s);
        assert_eq!(str_utf16_len(s), len16, "utf16_len mismatch for {s:?}");

        for idx in 0..=len16 + 2 {
            assert_eq!(str_char_code_at(s, idx), baseline::str_char_code_at(s, idx));
            assert_eq!(
                str_code_point_at(s, idx),
                baseline::str_code_point_at(s, idx)
            );
        }

        // Exhaustive slice, substring, and at (including negative and mid-surrogate bounds)
        let lo = -(len16 as isize) - 2;
        let hi = (len16 as isize) + 2;
        for a in lo..=hi {
            assert_eq!(str_at(s, a), baseline::str_at(s, a), "at({s:?}, {a})");
            assert_eq!(
                str_slice(s, a, None),
                baseline::str_slice(s, a, None),
                "slice({s:?}, {a}, None)"
            );
            assert_eq!(
                str_substring(s, a, None),
                baseline::str_substring(s, a, None),
                "substring({s:?}, {a}, None)"
            );
            for b in lo..=hi {
                assert_eq!(
                    str_slice(s, a, Some(b)),
                    baseline::str_slice(s, a, Some(b)),
                    "slice({s:?}, {a}, {b})"
                );
                assert_eq!(
                    str_substring(s, a, Some(b)),
                    baseline::str_substring(s, a, Some(b)),
                    "substring({s:?}, {a}, {b})"
                );
            }
        }

        // Overflow safety on isize::MIN / isize::MAX
        assert_eq!(str_at(s, isize::MIN), None);
        assert_eq!(str_at(s, isize::MAX), None);
        assert_eq!(
            str_slice(s, isize::MIN, Some(isize::MAX)),
            baseline::str_slice(s, isize::MIN, Some(isize::MAX))
        );
        assert_eq!(
            str_substring(s, isize::MIN, Some(isize::MAX)),
            baseline::str_substring(s, isize::MIN, Some(isize::MAX))
        );

        // split("") with various limits
        for lim in [None, Some(0), Some(1), Some(2), Some(3), Some(len16 + 2)] {
            assert_eq!(
                str_split(s, Some(""), lim),
                baseline::str_split_empty(s, lim),
                "split({s:?}, \"\", {lim:?})"
            );
        }

        // padStart / padEnd with ASCII, BMP, and surrogate-pair pads
        for pad in ["", "0", "._", "é", "😀", "a😀b"] {
            for target in [0, len16, len16 + 1, len16 + 3, len16 + 5] {
                assert_eq!(
                    str_pad_start(s, target, pad),
                    baseline::str_pad_start(s, target, pad),
                    "padStart({s:?}, {target}, {pad:?})"
                );
                assert_eq!(
                    str_pad_end(s, target, pad),
                    baseline::str_pad_end(s, target, pad),
                    "padEnd({s:?}, {target}, {pad:?})"
                );
            }
        }

        // startsWith / endsWith / includes across all UTF-16 offsets (including mid-surrogate!)
        let needles = ["", "A", "B", "😀", "🚀", "東京", "café", "\u{FFFD}", "nope"];
        for &needle in &needles {
            assert_eq!(
                str_ends_with(s, needle, None),
                baseline::str_ends_with(s, needle, None)
            );
            for pos in 0..=len16 + 2 {
                assert_eq!(
                    str_starts_with(s, needle, pos),
                    baseline::str_starts_with(s, needle, pos),
                    "startsWith({s:?}, {needle:?}, {pos})"
                );
                assert_eq!(
                    str_ends_with(s, needle, Some(pos)),
                    baseline::str_ends_with(s, needle, Some(pos)),
                    "endsWith({s:?}, {needle:?}, Some({pos}))"
                );
                assert_eq!(
                    str_includes(s, needle, pos),
                    baseline::str_includes(s, needle, pos),
                    "includes({s:?}, {needle:?}, {pos})"
                );
            }
        }
    }

    // Trim parity across all ES2022 whitespace code points
    let es_ws = [
        '\u{0009}', '\u{000A}', '\u{000B}', '\u{000C}', '\u{000D}', '\u{0020}', '\u{00A0}',
        '\u{1680}', '\u{2000}', '\u{200A}', '\u{2028}', '\u{2029}', '\u{202F}', '\u{205F}',
        '\u{3000}', '\u{FEFF}',
    ];
    for &w in &es_ws {
        let wrapped = format!("{w} x {w}");
        assert_eq!(str_trim(&wrapped), "x");
        assert_eq!(str_trim_start(&wrapped), format!("x {w}"));
        assert_eq!(str_trim_end(&wrapped), format!("{w} x"));
    }
    assert_eq!(str_trim("   \t\r\n  "), "");
    assert_eq!(str_replace_all("a😀b", "", "-"), "-a-😀-b-");
}

#[test]
fn parity_text_decoder_encoder_exhaustive() {
    let enc = TextEncoder::new();
    let dec_nonfatal = TextDecoder::new(false, false);
    let dec_fatal = TextDecoder::new(true, false);
    let dec_keep_bom = TextDecoder::new(false, true);

    // Exhaustive encode_into boundary test
    let utf8_str = "Aé東京😀🚀Z";
    for cap in 0..=utf8_str.len() + 4 {
        let mut d_opt = vec![0u8; cap];
        let mut d_base = vec![0u8; cap];
        let r_opt = enc.encode_into(utf8_str, &mut d_opt);
        let r_base = baseline::text_encoder_encode_into(utf8_str, &mut d_base);
        assert_eq!(r_opt, r_base, "encode_into counts mismatch at cap={cap}");
        assert_eq!(d_opt, d_base, "encode_into bytes mismatch at cap={cap}");
    }

    // Exhaustive ill-formed UTF-8 sequences matching WHATWG §8.1.1 maximal subpart
    let adversarial_inputs: Vec<Vec<u8>> = vec![
        vec![],
        b"pure ascii 0123456789".to_vec(),
        vec![0xEF, 0xBB, 0xBF, b'h', b'i'],
        vec![0xEF, 0xBB, 0xBF, 0xFF],
        vec![0xEF, 0xBB], // truncated BOM
        vec![0xC0, 0xAF], // overlong 2-byte
        vec![0xC1, 0xBF],
        vec![0xC2], // truncated 2-byte
        vec![0xC2, b'a'],
        vec![0xE0, 0x80, 0x80], // overlong 3-byte
        vec![0xE0, 0x9F, 0xBF],
        vec![0xE0, 0xA0], // truncated valid 2-byte prefix of 3-byte
        vec![0xE0, 0xA0, b'x'],
        vec![0xED, 0xA0, 0x80], // UTF-16 high surrogate in UTF-8
        vec![0xED, 0xBF, 0xBF], // UTF-16 low surrogate in UTF-8
        vec![0xED, 0x9F],       // valid prefix before surrogate range, truncated
        vec![0xF0, 0x80, 0x80, 0x80], // overlong 4-byte
        vec![0xF0, 0x8F, 0xBF, 0xBF],
        vec![0xF0, 0x90],             // truncated 2-of-4
        vec![0xF0, 0x90, 0x80],       // truncated 3-of-4
        vec![0xF0, 0x90, 0x80, b'z'], // valid 3-byte prefix then ASCII
        vec![0xF4, 0x90, 0x80, 0x80], // > U+10FFFF
        vec![0xF5, 0x80, 0x80, 0x80],
        vec![0xFE, 0xFF],
        // Valid + invalid + valid interleaved
        b"pre_\xF0\x9F\x98\x80_\xE0\xA0_\xFF_\xE6\x9D\xB1\xE4\xBA\xAC_post".to_vec(),
    ];

    for bytes in &adversarial_inputs {
        assert_eq!(
            dec_nonfatal.decode(bytes),
            baseline::text_decoder_decode(bytes, false, false),
            "non-fatal decode mismatch for {bytes:02X?}"
        );
        assert_eq!(
            dec_fatal.decode(bytes),
            baseline::text_decoder_decode(bytes, true, false),
            "fatal decode mismatch for {bytes:02X?}"
        );
        assert_eq!(
            dec_keep_bom.decode(bytes),
            baseline::text_decoder_decode(bytes, false, true),
            "keep_bom decode mismatch for {bytes:02X?}"
        );
    }

    // All single invalid bytes 0x80..=0xFF surrounded by ASCII
    for b in 0x80u8..=0xFFu8 {
        let seq = [b'a', b, b'z'];
        assert_eq!(
            dec_nonfatal.decode(&seq),
            baseline::text_decoder_decode(&seq, false, false)
        );
        assert_eq!(
            dec_fatal.decode(&seq),
            baseline::text_decoder_decode(&seq, true, false)
        );
    }
}

#[test]
fn parity_base64_url_date_clone_array_and_object_edge_cases() {
    // 1. Base64 decode/btoa/atob parity across lengths, whitespace, unpadded, and errors
    for len in 0..=67usize {
        let raw: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        let encoded = base64_encode(&raw);
        assert_eq!(base64_decode(&encoded), baseline::base64_decode(&encoded));
        assert_eq!(base64_decode(&encoded).unwrap(), raw);

        // Unpadded variant
        let unpadded = encoded.trim_end_matches('=');
        assert_eq!(base64_decode(unpadded), baseline::base64_decode(unpadded));

        // With WHATWG ASCII whitespace interspersed
        let spaced = format!(" \t{}\r\n\x0C ", encoded);
        assert_eq!(base64_decode(&spaced), baseline::base64_decode(&spaced));
    }
    for bad in [
        "A",
        "A=",
        "A==",
        "A===",
        "====",
        "Z=9v",
        "Zm9$",
        "Zm9=",  // non-zero trailing bits (0x3D -> low 2 bits != 0)
        "AB==",  // non-zero trailing bits (0x01 -> low 4 bits != 0)
        "Zm9v=", // misaligned padding
    ] {
        assert_eq!(
            base64_decode(bad),
            baseline::base64_decode(bad),
            "base64 error mismatch for {bad:?}"
        );
    }
    // btoa / atob round-trip for full Latin-1 0x00..=0xFF and pure ASCII
    let latin1: String = (0u8..=255u8).map(|b| b as char).collect();
    assert_eq!(atob(&btoa(&latin1).unwrap()).unwrap(), latin1);
    assert_eq!(atob(&btoa("PureASCII_12345!").unwrap()).unwrap(), "PureASCII_12345!");
    assert!(btoa("non-latin1: 😀").is_err());

    // 2. Percent-encoding & URL / URLSearchParams parity
    let uri_samples = [
        "",
        "plain_unreserved-123.456~",
        "hello world/café?a=1&b=2+3#frag 東京 😀 %20",
        "a*b-c.d_e f~g",
    ];
    for &u in &uri_samples {
        let pe = percent_encode(u);
        assert_eq!(pe, baseline::percent_encode(u));
        assert_eq!(percent_decode(&pe).unwrap(), u);

        let fe = form_urlencoded_encode(u);
        assert_eq!(fe, baseline::form_urlencoded_encode(u));
        assert_eq!(form_urlencoded_decode(&fe).unwrap(), u);
    }
    assert!(matches!(percent_decode("%2"), Err(JsError::UriError(_))));
    assert!(matches!(percent_decode("%ZZ"), Err(JsError::UriError(_))));
    assert!(matches!(percent_decode("%FF"), Err(JsError::UriError(_))));

    // UrlSearchParams::sort UTF-16 order & stability
    let mut sp = UrlSearchParams::new();
    sp.append("\u{FFFD}", "high_bmp");
    sp.append("😀", "surrogate_1");
    sp.append("a", "first");
    sp.append("😀", "surrogate_2");
    sp.append("a", "second");
    let mut sp_expected = sp.entries().to_vec();
    baseline::timsort(&mut sp_expected, &mut |a, b| {
        a.0.encode_utf16().cmp(b.0.encode_utf16())
    });
    sp.sort();
    assert_eq!(sp.entries(), sp_expected.as_slice());

    let url = Url::parse("https://user:pass@Example.ORG:8443/a/b/../c?k=v#h").unwrap();
    assert_eq!(url.origin(), "https://example.org:8443");
    assert_eq!(url.href(), "https://user:pass@example.org:8443/a/c?k=v#h");

    // 3. JsDate::to_iso_string parity across normal, negative, and extended years
    let date_ms_samples = [
        0.0,
        -0.0,
        -1.0,
        86_400_000.0,
        -62_167_219_200_000.0, // 0000-01-01T00:00:00.000Z
        -62_167_219_200_001.0, // -000001-12-31T23:59:59.999Z
        253_402_300_799_999.0, // 9999-12-31T23:59:59.999Z
        253_402_300_800_000.0, // +010000-01-01T00:00:00.000Z
        MAX_DATE_MS,
        -MAX_DATE_MS,
        MAX_DATE_MS + 1.0,
        f64::NAN,
    ];
    for &ms in &date_ms_samples {
        let d = JsDate::from_epoch_ms(ms);
        assert_eq!(
            d.to_iso_string(),
            baseline::to_iso_string(d),
            "to_iso_string mismatch for ms={ms}"
        );
        if let Ok(iso) = d.to_iso_string() {
            let parsed = JsDate::parse(&iso);
            assert_eq!(parsed.get_time(), d.get_time(), "ISO roundtrip failed for {iso}");
        }
    }

    // 4. structured_clone & structured_clone_heap parity (cycles + diamonds)
    let (dag_heap, dag_root) = build_heap_dag(64);
    let (opt_h, opt_r) = structured_clone_heap(&dag_heap, dag_root).unwrap();
    let (base_h, base_r) = baseline::structured_clone_heap(&dag_heap, dag_root).unwrap();
    assert_eq!(opt_h, base_h);
    assert_eq!(opt_r, base_r);

    // 5. SameValue / SameValueZero / strict_eq & Array edge cases (isize::MIN, NaN, -0.0)
    assert!(!JsVal::Number(0.0).same_value(&JsVal::Number(-0.0)));
    assert!(JsVal::Number(0.0).same_value_zero(&JsVal::Number(-0.0)));
    assert!(JsVal::Number(0.0).strict_eq(&JsVal::Number(-0.0)));
    assert!(JsVal::Number(f64::NAN).same_value(&JsVal::Number(f64::NAN)));
    assert!(JsVal::Number(f64::NAN).same_value_zero(&JsVal::Number(f64::NAN)));
    assert!(!JsVal::Number(f64::NAN).strict_eq(&JsVal::Number(f64::NAN)));

    let arr = vec![
        JsVal::Number(-0.0),
        JsVal::Number(f64::NAN),
        JsVal::Number(42.0),
    ];
    assert!(array_includes(&arr, &JsVal::Number(0.0), isize::MIN));
    assert!(array_includes(&arr, &JsVal::Number(f64::NAN), isize::MIN));
    assert!(!array_includes(&arr, &JsVal::Number(42.0), isize::MAX));
    assert_eq!(array_slice(&arr, Some(isize::MIN), Some(isize::MAX)).len(), 3);
    let mut sp_arr = arr.clone();
    let removed = array_splice(&mut sp_arr, isize::MIN, Some(1), vec![]);
    assert_eq!(removed.len(), 1);
    assert_eq!(sp_arr.len(), 2);
    assert_eq!(array_filter(&arr, |v, _| v.is_truthy()).len(), 1);
    assert_eq!(
        array_flat(&[JsVal::Array(vec![JsVal::Number(1.0)]), JsVal::Number(2.0)], 1),
        vec![JsVal::Number(1.0), JsVal::Number(2.0)]
    );
    assert_eq!(
        array_flat_map(&[JsVal::Number(1.0)], |v, _| JsVal::Array(vec![v.clone(), v.clone()])),
        vec![JsVal::Number(1.0), JsVal::Number(1.0)]
    );

    // 6. JsObject array-index count invariants across insert/overwrite/delete/re-insert/assign/clone
    let mut obj = JsObject::new();
    for i in 0..32usize {
        obj.set(format!("k_{i}"), JsVal::Number(i as f64)).unwrap();
    }
    obj.set("4294967294", JsVal::Number(1.0)).unwrap(); // max valid array index (u32::MAX - 1)
    obj.set("4294967295", JsVal::Number(2.0)).unwrap(); // NOT an array index (u32::MAX)
    obj.set("01", JsVal::Number(3.0)).unwrap(); // NOT an array index (leading zero)
    obj.set("0", JsVal::Number(0.0)).unwrap();
    obj.set("7", JsVal::Number(7.0)).unwrap();
    define_property(
        &mut obj,
        "3",
        PropertyDescriptor {
            value: JsVal::Number(3.0),
            writable: true,
            enumerable: false,
            configurable: true,
        },
    )
    .unwrap();
    let keys = object_keys(&obj);
    assert_eq!(&keys[..3], &["0", "7", "4294967294"]);
    assert_eq!(&keys[keys.len() - 2..], &["4294967295", "01"]);

    // Delete all array-index keys -> array_index_count returns to 0 and fast path resumes
    obj.delete("0").unwrap();
    obj.delete("3").unwrap();
    obj.delete("7").unwrap();
    obj.delete("4294967294").unwrap();
    let keys_after = object_keys(&obj);
    assert_eq!(keys_after[0], "k_0");
    assert_eq!(&keys_after[keys_after.len() - 2..], &["4294967295", "01"]);

    let rebuilt = object_from_entries(&object_entries(&obj));
    assert_eq!(object_keys(&rebuilt), keys_after);
    assert_eq!(object_values(&rebuilt), object_values(&obj));
    let mut assigned = JsObject::new();
    object_assign(&mut assigned, &[&obj]).unwrap();
    assert_eq!(object_keys(&assigned), keys_after);
    let cloned = structured_clone(&JsVal::Object(obj.clone())).unwrap();
    assert_eq!(cloned, JsVal::Object(rebuilt));

    // 7. array_sort stability parity against baseline TimSort
    let mut tagged = Vec::with_capacity(256);
    for i in 0..256usize {
        let mut o = JsObject::new();
        o.set("k", JsVal::Number(((i * 11 + 5) % 13) as f64)).unwrap();
        o.set("seq", JsVal::Number(i as f64)).unwrap();
        tagged.push(JsVal::Object(o));
    }
    let mut base_sorted = tagged.clone();
    let cmp_obj = |a: &JsVal, b: &JsVal| {
        let ka = match a {
            JsVal::Object(o) => o.get("k").map_or(0.0, JsVal::to_number),
            _ => 0.0,
        };
        let kb = match b {
            JsVal::Object(o) => o.get("k").map_or(0.0, JsVal::to_number),
            _ => 0.0,
        };
        ka.total_cmp(&kb)
    };
    array_sort(&mut tagged, cmp_obj);
    baseline::timsort(&mut base_sorted, &mut |a, b| cmp_obj(a, b));
    assert_eq!(tagged, base_sorted);
}

// ============================================================================
// Paired Baseline vs Optimized Microbenchmarks
// ============================================================================

fn median_us(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn bench_paired<R: PartialEq + core::fmt::Debug, B: FnMut() -> R, O: FnMut() -> R>(
    name: &str,
    mut base_fn: B,
    mut opt_fn: O,
) {
    let (warmup, trials) = if cfg!(debug_assertions) {
        (0usize, 1usize)
    } else {
        (2usize, 11usize)
    };

    // Always verify strict functional parity in both debug and release builds.
    let base_res = black_box(base_fn());
    let opt_res = black_box(opt_fn());
    assert_eq!(opt_res, base_res, "parity mismatch in benchmark {name}");

    if cfg!(debug_assertions) {
        return;
    }

    for _ in 0..warmup {
        black_box(base_fn());
        black_box(opt_fn());
    }
    let mut base_samples = Vec::with_capacity(trials);
    let mut opt_samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        black_box(base_fn());
        base_samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);

        let t1 = Instant::now();
        black_box(opt_fn());
        opt_samples.push(t1.elapsed().as_secs_f64() * 1_000_000.0);
    }
    let b_med = median_us(base_samples);
    let o_med = median_us(opt_samples);
    let speedup = if o_med > 0.0 { b_med / o_med } else { 0.0 };
    println!(
        "[bench] {name:<36} base={b_med:10.2}us  opt={o_med:10.2}us  speedup={speedup:6.2}x"
    );
}

#[test]
fn bench_es_stdlib_hot_paths() {
    let scale = if cfg!(debug_assertions) { 1usize } else { 10usize };

    // 1. JSON.stringify (64KB nested object, compact & pretty)
    let json_payload = build_64kb_json_object();
    let parsed_val = json_parse(&json_payload).unwrap();
    bench_paired(
        "json_stringify_64kb_compact",
        || baseline::json_stringify(black_box(&parsed_val), None).unwrap(),
        || json_stringify(black_box(&parsed_val), None).unwrap(),
    );
    bench_paired(
        "json_stringify_64kb_pretty",
        || baseline::json_stringify(black_box(&parsed_val), Some("  ")).unwrap(),
        || json_stringify(black_box(&parsed_val), Some("  ")).unwrap(),
    );

    // 2. JSON.stringify_heap (DAG with shared nodes)
    let dag_nodes = if cfg!(debug_assertions) { 32 } else { 400 };
    let (dag_heap, dag_root) = build_heap_dag(dag_nodes);
    bench_paired(
        "json_stringify_heap_dag",
        || baseline::json_stringify_heap(black_box(&dag_heap), dag_root, None).unwrap(),
        || json_stringify_heap(black_box(&dag_heap), dag_root, None).unwrap(),
    );

    // 3. structured_clone_heap (graph clone with shared nodes)
    bench_paired(
        "structured_clone_heap_graph",
        || {
            let (h, r) = baseline::structured_clone_heap(black_box(&dag_heap), dag_root).unwrap();
            (h.len(), r)
        },
        || {
            let (h, r) = structured_clone_heap(black_box(&dag_heap), dag_root).unwrap();
            (h.len(), r)
        },
    );

    // 4. array_sort (stable sort of JsObject array: clone-TimSort vs zero-clone slice::sort_by)
    let obj_count = if cfg!(debug_assertions) { 64 } else { 1_024 };
    let mut obj_vec = Vec::with_capacity(obj_count);
    for i in 0..obj_count {
        let mut o = JsObject::new();
        o.set("key", JsVal::Number(((i * 37 + 11) % 64) as f64))
            .unwrap();
        o.set("seq", JsVal::Number(i as f64)).unwrap();
        o.set("payload", JsVal::Str(format!("item_{i:04}_payload_string")))
            .unwrap();
        obj_vec.push(JsVal::Object(o));
    }
    let cmp_objs = |a: &JsVal, b: &JsVal| {
        let ka = match a {
            JsVal::Object(o) => o.get("key").map_or(0.0, JsVal::to_number),
            _ => 0.0,
        };
        let kb = match b {
            JsVal::Object(o) => o.get("key").map_or(0.0, JsVal::to_number),
            _ => 0.0,
        };
        ka.total_cmp(&kb)
    };
    bench_paired(
        "array_sort_1024_objects_stable",
        || {
            let mut v = obj_vec.clone();
            baseline::timsort(black_box(&mut v), &mut |a, b| cmp_objs(a, b));
            v.len()
        },
        || {
            let mut v = obj_vec.clone();
            array_sort(black_box(&mut v), cmp_objs);
            v.len()
        },
    );

    // 5. String.prototype UTF-16 methods on 64KB mixed UTF-8
    let big_utf8 = build_mixed_utf8_64kb();
    bench_paired(
        "str_utf16_len_64kb_utf8",
        || baseline::str_utf16_len(black_box(&big_utf8)),
        || str_utf16_len(black_box(&big_utf8)),
    );
    let slice_iters = 5 * scale;
    bench_paired(
        "str_slice_64kb_utf8_50x",
        || {
            let mut total = 0usize;
            for i in 0..slice_iters {
                let s = baseline::str_slice(
                    black_box(&big_utf8),
                    (i * 100) as isize,
                    Some((i * 100 + 256) as isize),
                );
                total += s.len();
            }
            total
        },
        || {
            let mut total = 0usize;
            for i in 0..slice_iters {
                let s = str_slice(
                    black_box(&big_utf8),
                    (i * 100) as isize,
                    Some((i * 100 + 256) as isize),
                );
                total += s.len();
            }
            total
        },
    );
    bench_paired(
        "str_includes_64kb_utf8_50x",
        || {
            let mut hits = 0usize;
            for i in 0..slice_iters {
                if baseline::str_includes(black_box(&big_utf8), "NEEDLE_END_🌐", i * 50) {
                    hits += 1;
                }
            }
            hits
        },
        || {
            let mut hits = 0usize;
            for i in 0..slice_iters {
                if str_includes(black_box(&big_utf8), "NEEDLE_END_🌐", i * 50) {
                    hits += 1;
                }
            }
            hits
        },
    );
    bench_paired(
        "str_ends_with_64kb_utf8_50x",
        || {
            let mut hits = 0usize;
            for _ in 0..slice_iters {
                if baseline::str_ends_with(black_box(&big_utf8), "NEEDLE_END_🌐", None) {
                    hits += 1;
                }
            }
            hits
        },
        || {
            let mut hits = 0usize;
            for _ in 0..slice_iters {
                if str_ends_with(black_box(&big_utf8), "NEEDLE_END_🌐", None) {
                    hits += 1;
                }
            }
            hits
        },
    );
    let pad_iters = 100 * scale;
    bench_paired(
        "str_pad_start_1000x",
        || {
            let mut total = 0usize;
            for _ in 0..pad_iters {
                total += baseline::str_pad_start(black_box("42"), 64, "0_😀").len();
            }
            total
        },
        || {
            let mut total = 0usize;
            for _ in 0..pad_iters {
                total += str_pad_start(black_box("42"), 64, "0_😀").len();
            }
            total
        },
    );

    // 6. TextDecoder & TextEncoder::encode_into on 64KB UTF-8
    let dec = TextDecoder::new(false, false);
    let enc = TextEncoder::new();
    bench_paired(
        "text_decoder_64kb_valid_utf8",
        || baseline::text_decoder_decode(black_box(big_utf8.as_bytes()), false, false).unwrap(),
        || dec.decode(black_box(big_utf8.as_bytes())).unwrap(),
    );
    bench_paired(
        "text_encoder_encode_into_64kb",
        || {
            let mut dst = vec![0u8; 40_000];
            baseline::text_encoder_encode_into(black_box(&big_utf8), &mut dst)
        },
        || {
            let mut dst = vec![0u8; 40_000];
            enc.encode_into(black_box(&big_utf8), &mut dst)
        },
    );

    // 7. Base64 decode on 64KB clean payload
    let b64_payload = base64_encode(big_utf8.as_bytes());
    bench_paired(
        "base64_decode_64kb_clean",
        || baseline::base64_decode(black_box(&b64_payload)).unwrap(),
        || base64_decode(black_box(&b64_payload)).unwrap(),
    );

    // 8. percent_encode on 16KB URL query text
    let url_raw: String = "https://example.com/search?q=café 東京 😀 &tag=a/b+c "
        .repeat(if cfg!(debug_assertions) { 32 } else { 300 });
    bench_paired(
        "percent_encode_16kb",
        || baseline::percent_encode(black_box(&url_raw)),
        || percent_encode(black_box(&url_raw)),
    );

    // 9. JsDate::to_iso_string
    let date_iters = 500 * scale;
    bench_paired(
        "js_date_to_iso_string_5000x",
        || {
            let mut total = 0usize;
            for i in 0..date_iters {
                let d = JsDate::from_epoch_ms((i as f64) * 86_400_123.0);
                total += baseline::to_iso_string(black_box(d)).unwrap().len();
            }
            total
        },
        || {
            let mut total = 0usize;
            for i in 0..date_iters {
                let d = JsDate::from_epoch_ms((i as f64) * 86_400_123.0);
                total += black_box(d).to_iso_string().unwrap().len();
            }
            total
        },
    );

    // 10. Standalone throughput checks for json_parse & array_sort_default (verify parity live)
    let json_str_payload = build_64kb_unescaped_json_string();
    let parsed_str = json_parse(&json_str_payload).unwrap();
    assert!(matches!(parsed_str, JsVal::Str(ref s) if s.len() == 65_536));

    let sort_n = if cfg!(debug_assertions) { 256 } else { 4_096 };
    let mut sort_arr = build_mixed_sort_vec(sort_n);
    let mut ref_sort_arr = sort_arr.clone();
    array_sort_default(&mut sort_arr);
    ref_sort_arr.sort_by(|a, b| match (a, b) {
        (JsVal::Undefined, JsVal::Undefined) => Ordering::Equal,
        (JsVal::Undefined, _) => Ordering::Greater,
        (_, JsVal::Undefined) => Ordering::Less,
        _ => a
            .to_js_string()
            .encode_utf16()
            .cmp(b.to_js_string().encode_utf16()),
    });
    assert_eq!(sort_arr.len(), ref_sort_arr.len());
    for (g, e) in sort_arr.iter().zip(ref_sort_arr.iter()) {
        assert!(g.same_value(e), "array_sort_default parity mismatch");
    }
}
