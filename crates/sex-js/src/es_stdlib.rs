// SPDX-License-Identifier: GPL-3.0-only
//! Pure `#![no_std]` + `alloc` ECMAScript Standard Library & Web Platform Core Builtins
//! for Kaleidoscope (`sex-js`).
//!
//! Provides:
//! - [`JsVal`] / [`JsObject`] / [`PropertyDescriptor`]: Dynamic ECMAScript value model
//!   and `Object` builtins (`define_property`, `get_own_property_descriptor`, `assign`,
//!   `keys`, `values`, `entries`, `from_entries`, `freeze`, `seal`, `is_frozen`, `is_sealed`).
//! - `Array.prototype` suite: `map`, `filter`, `reduce`, `reduce_right`, `flat`, `flat_map`,
//!   `find`, `find_index`, `some`, `every`, `includes` (`SameValueZero`), `slice`, `splice`,
//!   and a spec-compliant stable **TimSort** (`array_sort`).
//! - `String.prototype` Unicode methods: UTF-16 code-unit aware `slice`, `substring`,
//!   `split`, `trim`/`trim_start`/`trim_end`, `pad_start`/`pad_end`, `replace_all`,
//!   `starts_with`/`ends_with`/`includes`, `at`.
//! - Full RFC 8259 `JSON.parse` (surrogate pairs, depth limit `MAX_JSON_DEPTH = 128`,
//!   `reviver`) and `JSON.stringify` (cycle detection `TypeError`, `replacer`, `space`).
//! - Web Platform Core Builtins:
//!   - [`Url`] & [`UrlSearchParams`] (WHATWG URL parsing, resolution, percent-encoding).
//!   - [`TextEncoder`] / [`TextDecoder`] (UTF-8 with `U+FFFD` replacement & fatal mode).
//!   - [`base64_encode`] (`btoa`) / [`base64_decode`] (`atob`).
//!   - [`structured_clone`] & [`structured_clone_heap`] (cycle-safe deep clone, rejecting `Symbol`).
//!   - [`JsDate`] (UTC epoch ms <-> ISO-8601 with Howard Hinnant civil calendar math).

#![forbid(unsafe_code)]

extern crate alloc;

use alloc::collections::BTreeSet;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt::{self, Write as _};

// ============================================================================
// Fast Zero-Alloc Formatting & Lookup Primitives
// ============================================================================

const DEC_PAIR_LUT: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";
const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

const HEX_DECODE_LUT: [u8; 256] = {
    let mut lut = [0xFFu8; 256];
    let mut i = b'0';
    while i <= b'9' {
        lut[i as usize] = i - b'0';
        i += 1;
    }
    let mut i = b'a';
    while i <= b'f' {
        lut[i as usize] = i - b'a' + 10;
        i += 1;
    }
    let mut i = b'A';
    while i <= b'F' {
        lut[i as usize] = i - b'A' + 10;
        i += 1;
    }
    lut
};

/// Formats an unsigned `u64` into the tail of `buf`, returning the start index.
#[inline]
fn format_u64_into(mut n: u64, buf: &mut [u8; 24]) -> usize {
    let mut pos = 24usize;
    while n >= 100 {
        let rem = ((n % 100) as usize) * 2;
        n /= 100;
        pos -= 2;
        buf[pos] = DEC_PAIR_LUT[rem];
        buf[pos + 1] = DEC_PAIR_LUT[rem + 1];
    }
    if n >= 10 {
        let rem = (n as usize) * 2;
        pos -= 2;
        buf[pos] = DEC_PAIR_LUT[rem];
        buf[pos + 1] = DEC_PAIR_LUT[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + (n as u8);
    }
    pos
}

#[inline]
fn format_i64_into(v: i64, buf: &mut [u8; 24]) -> &str {
    let mut pos = format_u64_into(v.unsigned_abs(), buf);
    if v < 0 {
        pos -= 1;
        buf[pos] = b'-';
    }
    core::str::from_utf8(&buf[pos..]).unwrap_or("")
}

#[inline]
fn format_usize_into(v: usize, buf: &mut [u8; 24]) -> &str {
    let pos = format_u64_into(v as u64, buf);
    core::str::from_utf8(&buf[pos..]).unwrap_or("")
}

#[inline]
fn push_i128(v: i128, out: &mut String) {
    let mut buf = [0u8; 40];
    let mut pos = 40usize;
    let mut n = v.unsigned_abs();
    while n >= 100 {
        let rem = ((n % 100) as usize) * 2;
        n /= 100;
        pos -= 2;
        buf[pos] = DEC_PAIR_LUT[rem];
        buf[pos + 1] = DEC_PAIR_LUT[rem + 1];
    }
    if n >= 10 {
        let rem = (n as usize) * 2;
        pos -= 2;
        buf[pos] = DEC_PAIR_LUT[rem];
        buf[pos + 1] = DEC_PAIR_LUT[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + (n as u8);
    }
    if v < 0 {
        pos -= 1;
        buf[pos] = b'-';
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

/// Appends an `f64` formatted according to ECMAScript `Number::toString` directly into `out`.
#[inline]
fn push_js_number(n: f64, out: &mut String) {
    if n.is_nan() {
        out.push_str("NaN");
        return;
    }
    if n == 0.0 {
        out.push('0');
        return;
    }
    if n.is_infinite() {
        if n.is_sign_negative() {
            out.push_str("-Infinity");
        } else {
            out.push_str("Infinity");
        }
        return;
    }
    if f64_trunc(n) == n && f64_abs(n) < 1e15 {
        let mut buf = [0u8; 24];
        out.push_str(format_i64_into(n as i64, &mut buf));
        return;
    }
    let _ = write!(out, "{}", n);
}

// ============================================================================
// Pure-core float helpers (no_std safe — no libm/std dependency)
// ============================================================================

#[inline]
fn f64_abs(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
}

#[inline]
fn f64_trunc(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let abs = f64_abs(x);
    if abs >= 4_503_599_627_370_496.0 {
        // 2^52: already an exact integer
        return x;
    }
    let i = x as i64;
    if i == 0 && x.is_sign_negative() {
        -0.0
    } else {
        i as f64
    }
}

#[inline]
fn f64_floor(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let t = f64_trunc(x);
    if x < t {
        t - 1.0
    } else {
        t
    }
}

// ============================================================================
// Error & Dynamic Value Model
// ============================================================================

/// ECMAScript / Web Platform runtime error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JsError {
    TypeError(String),
    RangeError(String),
    SyntaxError(String),
    DataCloneError(String),
    UriError(String),
}

impl fmt::Display for JsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JsError::TypeError(msg) => write!(f, "TypeError: {}", msg),
            JsError::RangeError(msg) => write!(f, "RangeError: {}", msg),
            JsError::SyntaxError(msg) => write!(f, "SyntaxError: {}", msg),
            JsError::DataCloneError(msg) => write!(f, "DataCloneError: {}", msg),
            JsError::UriError(msg) => write!(f, "URIError: {}", msg),
        }
    }
}

/// Dynamic ECMAScript value model.
#[derive(Clone, Debug, PartialEq)]
pub enum JsVal {
    Undefined,
    Null,
    Bool(bool),
    Number(f64),
    BigInt(i128),
    Str(String),
    Symbol(u64, String),
    Array(Vec<JsVal>),
    Object(JsObject),
}

impl JsVal {
    /// ECMAScript `SameValue(x, y)` (ES2022 §7.2.10):
    /// `NaN` equals `NaN`, `+0.0` does NOT equal `-0.0`.
    #[inline]
    pub fn same_value(&self, other: &JsVal) -> bool {
        match (self, other) {
            (JsVal::Undefined, JsVal::Undefined) => true,
            (JsVal::Null, JsVal::Null) => true,
            (JsVal::Bool(a), JsVal::Bool(b)) => a == b,
            (JsVal::Number(a), JsVal::Number(b)) => {
                if a.is_nan() && b.is_nan() {
                    true
                } else {
                    a.to_bits() == b.to_bits()
                }
            }
            (JsVal::BigInt(a), JsVal::BigInt(b)) => a == b,
            (JsVal::Str(a), JsVal::Str(b)) => a == b,
            (JsVal::Symbol(a, _), JsVal::Symbol(b, _)) => a == b,
            (JsVal::Array(a), JsVal::Array(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.same_value(y))
            }
            (JsVal::Object(a), JsVal::Object(b)) => {
                if a.id != 0 && b.id != 0 {
                    a.id == b.id
                } else {
                    a == b
                }
            }
            _ => false,
        }
    }

    /// ECMAScript `SameValueZero(x, y)` (ES2022 §7.2.11):
    /// `NaN` equals `NaN`, `+0.0` equals `-0.0`.
    #[inline]
    pub fn same_value_zero(&self, other: &JsVal) -> bool {
        match (self, other) {
            (JsVal::Number(a), JsVal::Number(b)) => {
                if a.is_nan() && b.is_nan() {
                    true
                } else {
                    a == b
                }
            }
            _ => self.same_value(other),
        }
    }

    /// ECMAScript `IsStrictlyEqual(x, y)` (`===`):
    /// `NaN` never equals `NaN`, `+0.0` equals `-0.0`.
    #[inline]
    pub fn strict_eq(&self, other: &JsVal) -> bool {
        match (self, other) {
            (JsVal::Number(a), JsVal::Number(b)) => {
                if a.is_nan() || b.is_nan() {
                    false
                } else {
                    a == b
                }
            }
            _ => self.same_value(other),
        }
    }

    /// ECMAScript `ToBoolean` (ES2022 §7.1.2).
    #[inline]
    pub fn is_truthy(&self) -> bool {
        match self {
            JsVal::Undefined | JsVal::Null => false,
            JsVal::Bool(b) => *b,
            JsVal::Number(n) => !n.is_nan() && *n != 0.0,
            JsVal::BigInt(n) => *n != 0,
            JsVal::Str(s) => !s.is_empty(),
            JsVal::Symbol(_, _) | JsVal::Array(_) | JsVal::Object(_) => true,
        }
    }

    /// ECMAScript `typeof` operator string.
    #[inline]
    pub fn type_of(&self) -> &'static str {
        match self {
            JsVal::Undefined => "undefined",
            JsVal::Null => "object",
            JsVal::Bool(_) => "boolean",
            JsVal::Number(_) => "number",
            JsVal::BigInt(_) => "bigint",
            JsVal::Str(_) => "string",
            JsVal::Symbol(_, _) => "symbol",
            JsVal::Array(_) | JsVal::Object(_) => "object",
        }
    }

    /// Appends the ECMAScript `ToString` representation directly into `out`.
    fn push_js_string(&self, out: &mut String) {
        match self {
            JsVal::Undefined => out.push_str("undefined"),
            JsVal::Null => out.push_str("null"),
            JsVal::Bool(true) => out.push_str("true"),
            JsVal::Bool(false) => out.push_str("false"),
            JsVal::Number(n) => push_js_number(*n, out),
            JsVal::BigInt(n) => push_i128(*n, out),
            JsVal::Str(s) => out.push_str(s),
            JsVal::Symbol(_, desc) => {
                out.push_str("Symbol(");
                out.push_str(desc);
                out.push(')');
            }
            JsVal::Array(items) => {
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    match item {
                        JsVal::Undefined | JsVal::Null => {}
                        other => other.push_js_string(out),
                    }
                }
            }
            JsVal::Object(_) => out.push_str("[object Object]"),
        }
    }

    /// ECMAScript `ToString` conversion.
    pub fn to_js_string(&self) -> String {
        match self {
            JsVal::Undefined => String::from("undefined"),
            JsVal::Null => String::from("null"),
            JsVal::Bool(true) => String::from("true"),
            JsVal::Bool(false) => String::from("false"),
            JsVal::Number(n) => format_js_number(*n),
            JsVal::BigInt(n) => {
                let mut out = String::new();
                push_i128(*n, &mut out);
                out
            }
            JsVal::Str(s) => s.clone(),
            JsVal::Symbol(_, desc) => {
                let mut out = String::with_capacity(desc.len() + 8);
                out.push_str("Symbol(");
                out.push_str(desc);
                out.push(')');
                out
            }
            JsVal::Array(items) => {
                let mut out = String::with_capacity(items.len().saturating_mul(4));
                self.push_js_string(&mut out);
                out
            }
            JsVal::Object(_) => String::from("[object Object]"),
        }
    }

    /// ECMAScript `ToNumber` conversion for primitives.
    pub fn to_number(&self) -> f64 {
        match self {
            JsVal::Undefined => f64::NAN,
            JsVal::Null => 0.0,
            JsVal::Bool(true) => 1.0,
            JsVal::Bool(false) => 0.0,
            JsVal::Number(n) => *n,
            JsVal::BigInt(n) => *n as f64,
            JsVal::Str(s) => {
                let trimmed = str_trim(s);
                if trimmed.is_empty() {
                    0.0
                } else if trimmed == "Infinity" || trimmed == "+Infinity" {
                    f64::INFINITY
                } else if trimmed == "-Infinity" {
                    f64::NEG_INFINITY
                } else {
                    trimmed.parse::<f64>().unwrap_or(f64::NAN)
                }
            }
            JsVal::Symbol(_, _) | JsVal::Array(_) | JsVal::Object(_) => f64::NAN,
        }
    }
}

/// Format an `f64` according to ECMAScript `Number::toString`.
pub fn format_js_number(n: f64) -> String {
    if n.is_nan() {
        return String::from("NaN");
    }
    if n == 0.0 {
        return String::from("0");
    }
    if n.is_infinite() {
        return if n.is_sign_negative() {
            String::from("-Infinity")
        } else {
            String::from("Infinity")
        };
    }
    if f64_trunc(n) == n && f64_abs(n) < 1e15 {
        let mut buf = [0u8; 24];
        return String::from(format_i64_into(n as i64, &mut buf));
    }
    format!("{}", n)
}

// ============================================================================
// Object Builtins & Property Descriptors (ES2022 §10.1.6 / §20.1.2)
// ============================================================================

/// ECMAScript Data Property Descriptor.
#[derive(Clone, Debug, PartialEq)]
pub struct PropertyDescriptor {
    pub value: JsVal,
    pub writable: bool,
    pub enumerable: bool,
    pub configurable: bool,
}

impl PropertyDescriptor {
    /// Standard mutable, enumerable, configurable data descriptor.
    pub fn data(value: JsVal) -> Self {
        Self {
            value,
            writable: true,
            enumerable: true,
            configurable: true,
        }
    }

    /// Read-only, non-configurable, enumerable data descriptor.
    pub fn readonly(value: JsVal) -> Self {
        Self {
            value,
            writable: false,
            enumerable: true,
            configurable: false,
        }
    }

    /// Default `Object.defineProperty` descriptor (all booleans default to `false`).
    pub fn default_defined(value: JsVal) -> Self {
        Self {
            value,
            writable: false,
            enumerable: false,
            configurable: false,
        }
    }
}

/// Minimum live property count before lazily allocating an open-addressed lookup index.
/// Small objects (`< 16` properties) pay zero extra heap allocation and scan linearly in L1.
const JS_OBJECT_INDEX_THRESHOLD: usize = 16;
/// Sentinel marking an unoccupied slot in `JsObject::index`.
const JS_OBJECT_EMPTY_SLOT: u32 = u32::MAX;

/// Fast avalanche-mixed 64-bit string key hash (`#![no_std]`, zero `unsafe`).
#[inline]
fn hash_property_key(key: &str) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let bytes = key.as_bytes();
    let mut h: u64 = (bytes.len() as u64).wrapping_mul(K);
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let w = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        h = (h.rotate_left(5) ^ w).wrapping_mul(K);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= (b as u64) << (i * 8);
        }
        h = (h.rotate_left(5) ^ tail).wrapping_mul(K);
    }
    h ^= h >> 32;
    h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^ (h >> 32)
}

/// ECMAScript ordinary object with insertion-ordered properties, descriptors,
/// extensibility flag, and optional object identity for cycle detection.
#[derive(Clone)]
pub struct JsObject {
    /// Optional non-zero identity ID used by cycle detection in `JSON.stringify`
    /// and `SameValue` reference checks. `0` indicates an anonymous value object.
    pub id: u64,
    /// Insertion-ordered property storage; deleted slots become `None` (niche-optimized
    /// to zero extra bytes) and are compacted amortized-O(1) to keep `delete` O(1).
    entries: Vec<Option<(String, PropertyDescriptor)>>,
    /// Lazy power-of-two open-addressed index (`entry_idx` or `JS_OBJECT_EMPTY_SLOT`),
    /// allocated only once `live_len >= JS_OBJECT_INDEX_THRESHOLD`. Uses backward-shift
    /// deletion so the table never accumulates tombstones.
    index: Vec<u32>,
    live_len: usize,
    /// Count of live own properties whose key is a canonical array index (`0..u32::MAX`).
    /// When `0`, `Object.keys`/values/entries/assign/`JSON.stringify` iterate directly with
    /// zero index-sorting allocations.
    array_index_count: usize,
    extensible: bool,
}

impl PartialEq for JsObject {
    fn eq(&self, other: &Self) -> bool {
        if self.id != other.id
            || self.extensible != other.extensible
            || self.live_len != other.live_len
        {
            return false;
        }
        self.entries
            .iter()
            .flatten()
            .eq(other.entries.iter().flatten())
    }
}

impl fmt::Debug for JsObject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        struct LiveProps<'a>(&'a [Option<(String, PropertyDescriptor)>]);
        impl fmt::Debug for LiveProps<'_> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_list().entries(self.0.iter().flatten()).finish()
            }
        }
        f.debug_struct("JsObject")
            .field("id", &self.id)
            .field("properties", &LiveProps(&self.entries))
            .field("extensible", &self.extensible)
            .finish()
    }
}

impl Default for JsObject {
    fn default() -> Self {
        Self::new()
    }
}

impl JsObject {
    pub fn new() -> Self {
        Self {
            id: 0,
            entries: Vec::new(),
            index: Vec::new(),
            live_len: 0,
            array_index_count: 0,
            extensible: true,
        }
    }

    pub fn with_id(id: u64) -> Self {
        Self {
            id,
            entries: Vec::new(),
            index: Vec::new(),
            live_len: 0,
            array_index_count: 0,
            extensible: true,
        }
    }

    fn with_id_and_capacity(id: u64, cap: usize) -> Self {
        let index = if cap >= JS_OBJECT_INDEX_THRESHOLD {
            let table_cap = (cap.saturating_mul(2).saturating_add(1))
                .next_power_of_two()
                .max(32);
            vec![JS_OBJECT_EMPTY_SLOT; table_cap]
        } else {
            Vec::new()
        };
        Self {
            id,
            entries: Vec::with_capacity(cap),
            index,
            live_len: 0,
            array_index_count: 0,
            extensible: true,
        }
    }

    pub fn is_extensible(&self) -> bool {
        self.extensible
    }

    pub fn prevent_extensions(&mut self) {
        self.extensible = false;
    }

    pub fn len(&self) -> usize {
        self.live_len
    }

    pub fn is_empty(&self) -> bool {
        self.live_len == 0
    }

    #[inline]
    fn find_entry_idx(&self, key: &str) -> Option<usize> {
        if self.index.is_empty() {
            for (idx, entry) in self.entries.iter().enumerate() {
                if let Some((k, _)) = entry {
                    if k == key {
                        return Some(idx);
                    }
                }
            }
            return None;
        }
        let mask = self.index.len() - 1;
        let mut slot = (hash_property_key(key) as usize) & mask;
        loop {
            let entry_idx = self.index[slot];
            if entry_idx == JS_OBJECT_EMPTY_SLOT {
                return None;
            }
            let i = entry_idx as usize;
            if let Some((k, _)) = &self.entries[i] {
                if k == key {
                    return Some(i);
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Probes the open-addressed index for `key`. Returns `Ok((slot, entry_idx))` on hit,
    /// or `Err(empty_slot)` pointing to the first empty slot on miss.
    /// Caller must ensure `!self.index.is_empty()`.
    #[inline]
    fn probe_index(&self, key: &str) -> Result<(usize, usize), usize> {
        let mask = self.index.len() - 1;
        let mut slot = (hash_property_key(key) as usize) & mask;
        loop {
            let entry_idx = self.index[slot];
            if entry_idx == JS_OBJECT_EMPTY_SLOT {
                return Err(slot);
            }
            let i = entry_idx as usize;
            if let Some((k, _)) = &self.entries[i] {
                if k == key {
                    return Ok((slot, i));
                }
            }
            slot = (slot + 1) & mask;
        }
    }

    fn rebuild_index(&mut self) {
        if self.entries.len() > self.live_len {
            self.entries.retain(Option::is_some);
        }
        if self.live_len < JS_OBJECT_INDEX_THRESHOLD {
            self.index.clear();
            return;
        }
        let cap = (self.live_len.saturating_mul(2).saturating_add(1))
            .next_power_of_two()
            .max(32);
        self.index.clear();
        self.index.resize(cap, JS_OBJECT_EMPTY_SLOT);
        let mask = cap - 1;
        for (idx, entry) in self.entries.iter().enumerate() {
            if let Some((k, _)) = entry {
                let mut slot = (hash_property_key(k) as usize) & mask;
                while self.index[slot] != JS_OBJECT_EMPTY_SLOT {
                    slot = (slot + 1) & mask;
                }
                self.index[slot] = idx as u32;
            }
        }
    }

    #[inline]
    fn push_entry_with_slot(&mut self, key: String, desc: PropertyDescriptor, empty_slot: Option<usize>) {
        if parse_canonical_array_index(&key).is_some() {
            self.array_index_count += 1;
        }
        let new_idx = self.entries.len();
        self.entries.push(Some((key, desc)));
        self.live_len += 1;

        if self.index.is_empty() {
            if self.entries.len() >= JS_OBJECT_INDEX_THRESHOLD {
                if self.live_len < JS_OBJECT_INDEX_THRESHOLD {
                    // Small object accumulated tombstones from delete/re-insert churn:
                    // compact in place and keep zero index heap overhead.
                    self.entries.retain(Option::is_some);
                } else {
                    self.rebuild_index();
                }
            }
            return;
        }

        if self.live_len.saturating_mul(2) > self.index.len()
            || (self.entries.len() >= 32
                && self.entries.len() >= self.live_len.saturating_mul(2).saturating_add(16))
        {
            self.rebuild_index();
            return;
        }

        if let Some(slot) = empty_slot {
            self.index[slot] = new_idx as u32;
        } else {
            let mask = self.index.len() - 1;
            if let Some((k, _)) = &self.entries[new_idx] {
                let mut slot = (hash_property_key(k) as usize) & mask;
                while self.index[slot] != JS_OBJECT_EMPTY_SLOT {
                    slot = (slot + 1) & mask;
                }
                self.index[slot] = new_idx as u32;
            }
        }
    }

    /// Get property value if present.
    pub fn get(&self, key: &str) -> Option<&JsVal> {
        let idx = self.find_entry_idx(key)?;
        self.entries[idx].as_ref().map(|(_, d)| &d.value)
    }

    /// Check whether object has own property `key`.
    pub fn has_own(&self, key: &str) -> bool {
        self.find_entry_idx(key).is_some()
    }

    /// Set property value respecting `writable` and `extensible` invariants.
    pub fn set(&mut self, key: impl Into<String>, value: JsVal) -> Result<(), JsError> {
        let key_str = key.into();
        let (found_idx, empty_slot) = if self.index.is_empty() {
            (self.find_entry_idx(&key_str), None)
        } else {
            match self.probe_index(&key_str) {
                Ok((_, idx)) => (Some(idx), None),
                Err(slot) => (None, Some(slot)),
            }
        };

        if let Some(idx) = found_idx {
            if let Some((_, desc)) = &mut self.entries[idx] {
                if !desc.writable {
                    return Err(JsError::TypeError(format!(
                        "Cannot assign to read only property '{}'",
                        key_str
                    )));
                }
                desc.value = value;
            }
            return Ok(());
        }
        if !self.extensible {
            return Err(JsError::TypeError(format!(
                "Cannot add property '{}', object is not extensible",
                key_str
            )));
        }
        self.push_entry_with_slot(key_str, PropertyDescriptor::data(value), empty_slot);
        Ok(())
    }

    /// Delete own property (strict mode semantics: returns `TypeError` if non-configurable).
    pub fn delete(&mut self, key: &str) -> Result<bool, JsError> {
        if self.index.is_empty() {
            if let Some(pos) = self
                .entries
                .iter()
                .position(|e| matches!(e, Some((k, _)) if k == key))
            {
                if let Some((_, desc)) = &self.entries[pos] {
                    if !desc.configurable {
                        return Err(JsError::TypeError(format!(
                            "Cannot delete property '{}' of object",
                            key
                        )));
                    }
                }
                if parse_canonical_array_index(key).is_some() {
                    self.array_index_count -= 1;
                }
                self.entries[pos] = None;
                self.live_len -= 1;
            }
            return Ok(true);
        }

        let Ok((del_slot, entry_idx)) = self.probe_index(key) else {
            return Ok(true);
        };
        if let Some((_, desc)) = &self.entries[entry_idx] {
            if !desc.configurable {
                return Err(JsError::TypeError(format!(
                    "Cannot delete property '{}' of object",
                    key
                )));
            }
        }

        // Backward-shift deletion in open-addressed table (keeps table tombstone-free).
        let mask = self.index.len() - 1;
        let mut hole = del_slot;
        let mut cur = (hole + 1) & mask;
        loop {
            let next_idx = self.index[cur];
            if next_idx == JS_OBJECT_EMPTY_SLOT {
                self.index[hole] = JS_OBJECT_EMPTY_SLOT;
                break;
            }
            let home = match &self.entries[next_idx as usize] {
                Some((k, _)) => (hash_property_key(k) as usize) & mask,
                None => unreachable!("indexed property entry must be live"),
            };
            if (hole.wrapping_sub(home) & mask) < (cur.wrapping_sub(home) & mask) {
                self.index[hole] = next_idx;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }

        if parse_canonical_array_index(key).is_some() {
            self.array_index_count -= 1;
        }
        self.entries[entry_idx] = None;
        self.live_len -= 1;

        if self.entries.len() >= 32
            && self.entries.len() >= self.live_len.saturating_mul(2).saturating_add(16)
        {
            self.rebuild_index();
        }
        Ok(true)
    }

    fn define_own_property(
        &mut self,
        key: &str,
        desc: PropertyDescriptor,
    ) -> Result<(), JsError> {
        let (found_idx, empty_slot) = if self.index.is_empty() {
            (self.find_entry_idx(key), None)
        } else {
            match self.probe_index(key) {
                Ok((_, idx)) => (Some(idx), None),
                Err(slot) => (None, Some(slot)),
            }
        };

        if let Some(idx) = found_idx {
            if let Some((_, current)) = &mut self.entries[idx] {
                if !current.configurable {
                    if desc.configurable {
                        return Err(JsError::TypeError(format!(
                            "Cannot redefine property '{}': configurable cannot become true",
                            key
                        )));
                    }
                    if desc.enumerable != current.enumerable {
                        return Err(JsError::TypeError(format!(
                            "Cannot redefine property '{}': enumerable cannot change",
                            key
                        )));
                    }
                    if !current.writable {
                        if desc.writable {
                            return Err(JsError::TypeError(format!(
                                "Cannot redefine property '{}': writable cannot become true",
                                key
                            )));
                        }
                        if !desc.value.same_value(&current.value) {
                            return Err(JsError::TypeError(format!(
                                "Cannot redefine non-writable property '{}'",
                                key
                            )));
                        }
                    }
                }
                *current = desc;
            }
            return Ok(());
        }
        if !self.extensible {
            return Err(JsError::TypeError(format!(
                "Cannot define property '{}', object is not extensible",
                key
            )));
        }
        self.push_entry_with_slot(String::from(key), desc, empty_slot);
        Ok(())
    }

    /// Visits own enumerable properties in ECMAScript `OrdinaryOwnPropertyKeys` order:
    /// 1. Array index keys (`0 <= n < 2^32 - 1`) in ascending numeric order
    /// 2. Other string keys in chronological insertion order
    /// When `array_index_count == 0`, performs zero heap allocations and zero key parsing.
    #[inline]
    fn for_each_enumerable<F>(&self, mut f: F)
    where
        F: FnMut(&str, &PropertyDescriptor),
    {
        if self.array_index_count == 0 {
            for (k, d) in self.entries.iter().flatten() {
                if d.enumerable {
                    f(k, d);
                }
            }
            return;
        }
        let mut array_indices: Vec<(u32, usize)> = Vec::with_capacity(self.array_index_count);
        for (idx, entry) in self.entries.iter().enumerate() {
            let Some((k, d)) = entry else {
                continue;
            };
            if !d.enumerable {
                continue;
            }
            if let Some(arr_idx) = parse_canonical_array_index(k) {
                array_indices.push((arr_idx, idx));
            }
        }
        array_indices.sort_unstable_by_key(|&(n, _)| n);
        for (_, idx) in array_indices {
            if let Some((k, d)) = &self.entries[idx] {
                f(k, d);
            }
        }
        for (k, d) in self.entries.iter().flatten() {
            if d.enumerable && parse_canonical_array_index(k).is_none() {
                f(k, d);
            }
        }
    }

    /// Fallible variant of [`Self::for_each_enumerable`].
    #[inline]
    fn try_for_each_enumerable<F>(&self, mut f: F) -> Result<(), JsError>
    where
        F: FnMut(&str, &PropertyDescriptor) -> Result<(), JsError>,
    {
        if self.array_index_count == 0 {
            for (k, d) in self.entries.iter().flatten() {
                if d.enumerable {
                    f(k, d)?;
                }
            }
            return Ok(());
        }
        let mut array_indices: Vec<(u32, usize)> = Vec::with_capacity(self.array_index_count);
        for (idx, entry) in self.entries.iter().enumerate() {
            let Some((k, d)) = entry else {
                continue;
            };
            if !d.enumerable {
                continue;
            }
            if let Some(arr_idx) = parse_canonical_array_index(k) {
                array_indices.push((arr_idx, idx));
            }
        }
        array_indices.sort_unstable_by_key(|&(n, _)| n);
        for (_, idx) in array_indices {
            if let Some((k, d)) = &self.entries[idx] {
                f(k, d)?;
            }
        }
        for (k, d) in self.entries.iter().flatten() {
            if d.enumerable && parse_canonical_array_index(k).is_none() {
                f(k, d)?;
            }
        }
        Ok(())
    }
}

/// Parses a canonical ECMAScript array index (`0..=u32::MAX - 1`, no leading zeros except `"0"`).
#[inline]
fn parse_canonical_array_index(s: &str) -> Option<u32> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len == 0 || len > 10 {
        return None;
    }
    let first = bytes[0];
    if !first.is_ascii_digit() {
        return None;
    }
    if first == b'0' {
        return if len == 1 { Some(0) } else { None };
    }
    let mut val = (first - b'0') as u64;
    for &b in &bytes[1..] {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val * 10 + (b - b'0') as u64;
    }
    if val >= (u32::MAX as u64) {
        None
    } else {
        Some(val as u32)
    }
}

/// `Object.defineProperty(obj, key, descriptor)` enforcing ES2022 §10.1.6.3 invariants.
pub fn define_property(
    obj: &mut JsObject,
    key: &str,
    desc: PropertyDescriptor,
) -> Result<(), JsError> {
    obj.define_own_property(key, desc)
}

/// `Object.getOwnPropertyDescriptor(obj, key)`.
pub fn get_own_property_descriptor(obj: &JsObject, key: &str) -> Option<PropertyDescriptor> {
    let idx = obj.find_entry_idx(key)?;
    obj.entries[idx].as_ref().map(|(_, d)| d.clone())
}

/// `Object.assign(target, ...sources)` — copies enumerable own properties in spec key order.
pub fn object_assign(target: &mut JsObject, sources: &[&JsObject]) -> Result<(), JsError> {
    for src in sources {
        src.try_for_each_enumerable(|k, d| target.set(k, d.value.clone()))?;
    }
    Ok(())
}

/// `Object.keys(obj)` — enumerable own keys in ECMAScript property order.
pub fn object_keys(obj: &JsObject) -> Vec<String> {
    let mut out = Vec::with_capacity(obj.live_len);
    obj.for_each_enumerable(|k, _| out.push(String::from(k)));
    out
}

/// `Object.values(obj)` — enumerable own values in ECMAScript property order.
pub fn object_values(obj: &JsObject) -> Vec<JsVal> {
    let mut out = Vec::with_capacity(obj.live_len);
    obj.for_each_enumerable(|_, d| out.push(d.value.clone()));
    out
}

/// `Object.entries(obj)` — enumerable own `(key, value)` pairs in ECMAScript property order.
pub fn object_entries(obj: &JsObject) -> Vec<(String, JsVal)> {
    let mut out = Vec::with_capacity(obj.live_len);
    obj.for_each_enumerable(|k, d| out.push((String::from(k), d.value.clone())));
    out
}

/// `Object.fromEntries(entries)`.
pub fn object_from_entries(entries: &[(String, JsVal)]) -> JsObject {
    let mut obj = JsObject::with_id_and_capacity(0, entries.len());
    for (k, v) in entries {
        let _ = obj.set(k.clone(), v.clone());
    }
    obj
}

/// `Object.freeze(obj)` — prevents extensions and marks all own properties non-writable & non-configurable.
pub fn object_freeze(obj: &mut JsObject) {
    obj.extensible = false;
    for (_, d) in obj.entries.iter_mut().flatten() {
        d.writable = false;
        d.configurable = false;
    }
}

/// `Object.seal(obj)` — prevents extensions and marks all own properties non-configurable.
pub fn object_seal(obj: &mut JsObject) {
    obj.extensible = false;
    for (_, d) in obj.entries.iter_mut().flatten() {
        d.configurable = false;
    }
}

/// `Object.isFrozen(obj)`.
pub fn object_is_frozen(obj: &JsObject) -> bool {
    !obj.extensible
        && obj
            .entries
            .iter()
            .flatten()
            .all(|(_, d)| !d.configurable && !d.writable)
}

/// `Object.isSealed(obj)`.
pub fn object_is_sealed(obj: &JsObject) -> bool {
    !obj.extensible
        && obj
            .entries
            .iter()
            .flatten()
            .all(|(_, d)| !d.configurable)
}

// ============================================================================
// Array.prototype Suite & Stable TimSort (ES2019+)
// ============================================================================

/// `Array.prototype.map`.
pub fn array_map<F>(arr: &[JsVal], mut f: F) -> Vec<JsVal>
where
    F: FnMut(&JsVal, usize) -> JsVal,
{
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        out.push(f(item, i));
    }
    out
}

/// `Array.prototype.filter`.
pub fn array_filter<F>(arr: &[JsVal], mut f: F) -> Vec<JsVal>
where
    F: FnMut(&JsVal, usize) -> bool,
{
    let mut out = Vec::new();
    for (i, item) in arr.iter().enumerate() {
        if f(item, i) {
            out.push(item.clone());
        }
    }
    out
}

/// `Array.prototype.reduce`.
pub fn array_reduce<F>(
    arr: &[JsVal],
    initial: Option<JsVal>,
    mut f: F,
) -> Result<JsVal, JsError>
where
    F: FnMut(JsVal, &JsVal, usize) -> JsVal,
{
    let (mut acc, start) = match initial {
        Some(init) => (init, 0),
        None => {
            if arr.is_empty() {
                return Err(JsError::TypeError(String::from(
                    "Reduce of empty array with no initial value",
                )));
            }
            (arr[0].clone(), 1)
        }
    };
    for (i, item) in arr.iter().enumerate().skip(start) {
        acc = f(acc, item, i);
    }
    Ok(acc)
}

/// `Array.prototype.reduceRight`.
pub fn array_reduce_right<F>(
    arr: &[JsVal],
    initial: Option<JsVal>,
    mut f: F,
) -> Result<JsVal, JsError>
where
    F: FnMut(JsVal, &JsVal, usize) -> JsVal,
{
    let (mut acc, end) = match initial {
        Some(init) => (init, arr.len()),
        None => {
            if arr.is_empty() {
                return Err(JsError::TypeError(String::from(
                    "Reduce of empty array with no initial value",
                )));
            }
            (arr[arr.len() - 1].clone(), arr.len() - 1)
        }
    };
    for i in (0..end).rev() {
        acc = f(acc, &arr[i], i);
    }
    Ok(acc)
}

/// `Array.prototype.flat(depth)`.
pub fn array_flat(arr: &[JsVal], depth: usize) -> Vec<JsVal> {
    let mut out = Vec::with_capacity(arr.len());
    flatten_into(arr, depth, &mut out);
    out
}

fn flatten_into(arr: &[JsVal], depth: usize, out: &mut Vec<JsVal>) {
    for item in arr {
        if depth > 0 {
            if let JsVal::Array(inner) = item {
                flatten_into(inner, depth - 1, out);
                continue;
            }
        }
        out.push(item.clone());
    }
}

/// `Array.prototype.flatMap`.
pub fn array_flat_map<F>(arr: &[JsVal], mut f: F) -> Vec<JsVal>
where
    F: FnMut(&JsVal, usize) -> JsVal,
{
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        match f(item, i) {
            JsVal::Array(inner) => out.extend(inner),
            other => out.push(other),
        }
    }
    out
}

/// `Array.prototype.find`.
pub fn array_find<F>(arr: &[JsVal], mut f: F) -> Option<JsVal>
where
    F: FnMut(&JsVal, usize) -> bool,
{
    for (i, item) in arr.iter().enumerate() {
        if f(item, i) {
            return Some(item.clone());
        }
    }
    None
}

/// `Array.prototype.findIndex` (returns `-1` if not found).
pub fn array_find_index<F>(arr: &[JsVal], mut f: F) -> isize
where
    F: FnMut(&JsVal, usize) -> bool,
{
    for (i, item) in arr.iter().enumerate() {
        if f(item, i) {
            return i as isize;
        }
    }
    -1
}

/// `Array.prototype.some`.
pub fn array_some<F>(arr: &[JsVal], mut f: F) -> bool
where
    F: FnMut(&JsVal, usize) -> bool,
{
    for (i, item) in arr.iter().enumerate() {
        if f(item, i) {
            return true;
        }
    }
    false
}

/// `Array.prototype.every`.
pub fn array_every<F>(arr: &[JsVal], mut f: F) -> bool
where
    F: FnMut(&JsVal, usize) -> bool,
{
    for (i, item) in arr.iter().enumerate() {
        if !f(item, i) {
            return false;
        }
    }
    true
}

/// `Array.prototype.includes(searchElement, fromIndex)` using `SameValueZero`.
pub fn array_includes(arr: &[JsVal], search: &JsVal, from_index: isize) -> bool {
    let len = arr.len();
    if len == 0 {
        return false;
    }
    let start = resolve_index(from_index, len);
    if start >= len {
        return false;
    }
    for item in &arr[start..] {
        if item.same_value_zero(search) {
            return true;
        }
    }
    false
}

/// `Array.prototype.slice(start, end)`.
pub fn array_slice(arr: &[JsVal], start: Option<isize>, end: Option<isize>) -> Vec<JsVal> {
    let len = arr.len();
    let s = start.map_or(0, |i| resolve_index(i, len));
    let e = end.map_or(len, |i| resolve_index(i, len));
    if s >= e || s >= len {
        return Vec::new();
    }
    arr[s..e].to_vec()
}

/// `Array.prototype.splice(start, deleteCount, ...items)`.
pub fn array_splice(
    arr: &mut Vec<JsVal>,
    start: isize,
    delete_count: Option<usize>,
    items: Vec<JsVal>,
) -> Vec<JsVal> {
    let len = arr.len();
    let actual_start = resolve_index(start, len);
    let max_del = len.saturating_sub(actual_start);
    let actual_del = match delete_count {
        Some(dc) => dc.min(max_del),
        None => max_del,
    };
    arr.splice(actual_start..(actual_start + actual_del), items)
        .collect()
}

#[inline]
fn resolve_index(index: isize, len: usize) -> usize {
    if index < 0 {
        len.saturating_sub(index.unsigned_abs())
    } else {
        (index as usize).min(len)
    }
}

/// Compare two valid UTF-8 byte slices in ECMAScript UTF-16 code unit order.
/// Fast-paths shared byte prefixes and ASCII divergence without UTF-16 decoding,
/// falling back to exact `encode_utf16()` comparison only when a non-ASCII scalar diverges.
#[inline]
fn cmp_utf16_bytes(ab: &[u8], bb: &[u8]) -> Ordering {
    if let (Some(&a0), Some(&b0)) = (ab.first(), bb.first()) {
        if a0 != b0 && a0 < 0x80 && b0 < 0x80 {
            return a0.cmp(&b0);
        }
    }
    let min_len = ab.len().min(bb.len());
    let mut i = 0usize;
    while i + 8 <= min_len {
        let wa = u64::from_ne_bytes([
            ab[i], ab[i + 1], ab[i + 2], ab[i + 3], ab[i + 4], ab[i + 5], ab[i + 6], ab[i + 7],
        ]);
        let wb = u64::from_ne_bytes([
            bb[i], bb[i + 1], bb[i + 2], bb[i + 3], bb[i + 4], bb[i + 5], bb[i + 6], bb[i + 7],
        ]);
        if wa != wb {
            break;
        }
        i += 8;
    }
    while i < min_len && ab[i] == bb[i] {
        i += 1;
    }
    if i == min_len {
        return ab.len().cmp(&bb.len());
    }
    let ba = ab[i];
    let bb_i = bb[i];
    if ba < 0x80 && bb_i < 0x80 {
        return ba.cmp(&bb_i);
    }
    // Back up at most 3 bytes to the start of the diverging UTF-8 scalar value.
    // Because `ab[..i] == bb[..i]`, the resulting index is a char boundary in both slices.
    while i > 0 && (ab[i] & 0xC0) == 0x80 {
        i -= 1;
    }
    let sa = core::str::from_utf8(&ab[i..]).unwrap_or("");
    let sb = core::str::from_utf8(&bb[i..]).unwrap_or("");
    sa.encode_utf16().cmp(sb.encode_utf16())
}

/// Precomputed sort key for `array_sort_default` (Schwartzian transform).
/// Eliminates per-comparison `to_js_string()` heap allocations: `Undefined`, `Null`,
/// `Bool`, `Str`, `Object`, and finite integer `Number` (`|n| < 1e15`) allocate zero heap bytes.
enum DefaultSortKey<'a> {
    Borrowed(&'a str),
    Inline { buf: [u8; 22], len: u8 },
    Owned(String),
    Undefined,
}

impl<'a> DefaultSortKey<'a> {
    #[inline]
    fn from_js_val(val: &'a JsVal) -> Self {
        match val {
            JsVal::Undefined => Self::Undefined,
            JsVal::Null => Self::Borrowed("null"),
            JsVal::Bool(true) => Self::Borrowed("true"),
            JsVal::Bool(false) => Self::Borrowed("false"),
            JsVal::Str(s) => Self::Borrowed(s.as_str()),
            JsVal::Object(_) => Self::Borrowed("[object Object]"),
            JsVal::Number(n) => {
                let n = *n;
                if n.is_nan() {
                    Self::Borrowed("NaN")
                } else if n == 0.0 {
                    Self::Borrowed("0")
                } else if n.is_infinite() {
                    if n.is_sign_negative() {
                        Self::Borrowed("-Infinity")
                    } else {
                        Self::Borrowed("Infinity")
                    }
                } else if f64_trunc(n) == n && f64_abs(n) < 1e15 {
                    Self::from_i64(n as i64)
                } else {
                    Self::Owned(format!("{}", n))
                }
            }
            JsVal::BigInt(n) => Self::Owned(format!("{}", n)),
            JsVal::Symbol(_, _) | JsVal::Array(_) => Self::Owned(val.to_js_string()),
        }
    }

    #[inline]
    fn from_i64(v: i64) -> Self {
        let mut tmp = [0u8; 24];
        let mut pos = format_u64_into(v.unsigned_abs(), &mut tmp);
        if v < 0 {
            pos -= 1;
            tmp[pos] = b'-';
        }
        let len = 24 - pos;
        let mut buf = [0u8; 22];
        buf[..len].copy_from_slice(&tmp[pos..]);
        Self::Inline {
            buf,
            len: len as u8,
        }
    }

    #[inline]
    fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Borrowed(s) => Some(s.as_bytes()),
            Self::Inline { buf, len } => Some(&buf[..*len as usize]),
            Self::Owned(s) => Some(s.as_bytes()),
            Self::Undefined => None,
        }
    }

    #[inline]
    fn cmp_utf16(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Undefined, Self::Undefined) => Ordering::Equal,
            (Self::Undefined, _) => Ordering::Greater,
            (_, Self::Undefined) => Ordering::Less,
            (
                Self::Inline { buf: ab, len: al },
                Self::Inline { buf: bb, len: bl },
            ) => ab[..*al as usize].cmp(&bb[..*bl as usize]),
            _ => {
                let (Some(ab), Some(bb)) = (self.as_bytes(), other.as_bytes()) else {
                    unreachable!("non-Undefined sort keys always have bytes");
                };
                cmp_utf16_bytes(ab, bb)
            }
        }
    }
}

/// Default ECMAScript `Array.prototype.sort` comparator:
/// `Undefined` elements are sorted to the end; all other values are compared by
/// UTF-16 code unit order of their `ToString()` representation.
pub fn default_js_compare(a: &JsVal, b: &JsVal) -> Ordering {
    let ka = DefaultSortKey::from_js_val(a);
    let kb = DefaultSortKey::from_js_val(b);
    ka.cmp_utf16(&kb)
}

/// Stable `Array.prototype.sort` (ES2019+ stability guarantee, zero element clones).
pub fn array_sort<F>(arr: &mut [JsVal], compare: F)
where
    F: FnMut(&JsVal, &JsVal) -> Ordering,
{
    arr.sort_by(compare);
}

/// Stable `Array.prototype.sort()` with default ECMAScript lexicographic UTF-16 comparator.
/// Uses an `O(N)` Schwartzian transform to precompute sort keys once, sorts stably per ES2019+,
/// and applies the resulting permutation in place in `<= N` swaps without cloning `JsVal`s.
pub fn array_sort_default(arr: &mut [JsVal]) {
    let n = arr.len();
    if n < 2 {
        return;
    }
    let mut keys: Vec<(DefaultSortKey<'_>, usize)> = Vec::with_capacity(n);
    for (idx, val) in arr.iter().enumerate() {
        keys.push((DefaultSortKey::from_js_val(val), idx));
    }
    keys.sort_by(|(ka, _), (kb, _)| ka.cmp_utf16(kb));

    // Extract permutation and drop `keys` so borrows on `arr` are released before swapping.
    let mut perm: Vec<usize> = keys.into_iter().map(|(_, orig_idx)| orig_idx).collect();

    // Apply `perm[dst] = src` in place via cycle decomposition.
    for i in 0..n {
        if perm[i] == i {
            continue;
        }
        let mut cur = i;
        loop {
            let next = perm[cur];
            perm[cur] = cur;
            if next == i {
                break;
            }
            arr.swap(cur, next);
            cur = next;
        }
    }
}

// ============================================================================
// String.prototype Unicode & UTF-16 Methods (ES2022 §22.1.3)
// ============================================================================

/// Returns the ECMAScript `.length` (number of UTF-16 code units).
/// Branchless auto-vectorizable chunked counter:
/// `utf16_len = bytes.len() - continuation_bytes + four_byte_lead_bytes`.
#[inline]
pub fn str_utf16_len(s: &str) -> usize {
    let bytes = s.as_bytes();
    let mut cont = 0usize;
    let mut lead4 = 0usize;
    for chunk in bytes.chunks(128) {
        let mut c = 0u8;
        let mut l4 = 0u8;
        for &b in chunk {
            c += ((b & 0xC0) == 0x80) as u8;
            l4 += (b >= 0xF0) as u8;
        }
        cont += c as usize;
        lead4 += l4 as usize;
    }
    bytes.len() - cont + lead4
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Utf16Loc {
    Boundary(usize),
    MidSurrogate { char_start: usize, char_end: usize },
    PastEnd,
}

/// Maps a UTF-16 code-unit offset to its UTF-8 byte location without allocating.
#[inline]
fn utf16_offset_to_utf8(s: &str, target_u16: usize) -> Utf16Loc {
    const HI_80: u64 = 0x8080_8080_8080_8080;
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut bpos = 0usize;
    let mut u16_pos = 0usize;

    while u16_pos + 8 <= target_u16 && bpos + 8 <= len {
        let w = u64::from_ne_bytes([
            bytes[bpos],
            bytes[bpos + 1],
            bytes[bpos + 2],
            bytes[bpos + 3],
            bytes[bpos + 4],
            bytes[bpos + 5],
            bytes[bpos + 6],
            bytes[bpos + 7],
        ]);
        if (w & HI_80) != 0 {
            break;
        }
        bpos += 8;
        u16_pos += 8;
    }

    while bpos < len {
        if u16_pos == target_u16 {
            return Utf16Loc::Boundary(bpos);
        }
        let b = bytes[bpos];
        if b < 0x80 {
            bpos += 1;
            u16_pos += 1;
        } else if b < 0xE0 {
            bpos += 2;
            u16_pos += 1;
        } else if b < 0xF0 {
            bpos += 3;
            u16_pos += 1;
        } else {
            if u16_pos + 1 == target_u16 {
                return Utf16Loc::MidSurrogate {
                    char_start: bpos,
                    char_end: bpos + 4,
                };
            }
            bpos += 4;
            u16_pos += 2;
        }
    }

    if u16_pos == target_u16 {
        Utf16Loc::Boundary(len)
    } else {
        Utf16Loc::PastEnd
    }
}

/// Appends the UTF-16 code-unit slice `s[from..to]` (`0 <= from < to`) directly into `out`,
/// emitting `U+FFFD` only when `from` or `to` splits a 4-byte UTF-8 surrogate pair.
fn push_utf16_slice(s: &str, from: usize, to: usize, out: &mut String) {
    debug_assert!(from < to);
    match utf16_offset_to_utf8(s, from) {
        Utf16Loc::Boundary(b_from) => {
            let tail = &s[b_from..];
            match utf16_offset_to_utf8(tail, to - from) {
                Utf16Loc::Boundary(rel_to) => out.push_str(&tail[..rel_to]),
                Utf16Loc::MidSurrogate { char_start, .. } => {
                    out.push_str(&tail[..char_start]);
                    out.push('\u{FFFD}');
                }
                Utf16Loc::PastEnd => out.push_str(tail),
            }
        }
        Utf16Loc::MidSurrogate { char_end, .. } => {
            out.push('\u{FFFD}');
            let rem = to - from - 1;
            if rem > 0 {
                let tail = &s[char_end..];
                match utf16_offset_to_utf8(tail, rem) {
                    Utf16Loc::Boundary(rel_to) => out.push_str(&tail[..rel_to]),
                    Utf16Loc::MidSurrogate { char_start, .. } => {
                        out.push_str(&tail[..char_start]);
                        out.push('\u{FFFD}');
                    }
                    Utf16Loc::PastEnd => out.push_str(tail),
                }
            }
        }
        Utf16Loc::PastEnd => {}
    }
}

/// Returns the UTF-16 code unit at `index` (`String.prototype.charCodeAt`).
pub fn str_char_code_at(s: &str, index: usize) -> Option<u16> {
    match utf16_offset_to_utf8(s, index) {
        Utf16Loc::Boundary(bpos) => {
            let ch = s[bpos..].chars().next()?;
            let mut buf = [0u16; 2];
            ch.encode_utf16(&mut buf);
            Some(buf[0])
        }
        Utf16Loc::MidSurrogate { char_start, .. } => {
            let ch = s[char_start..].chars().next()?;
            let mut buf = [0u16; 2];
            ch.encode_utf16(&mut buf);
            Some(buf[1])
        }
        Utf16Loc::PastEnd => None,
    }
}

/// Returns the Unicode code point at UTF-16 code unit offset `index` (`String.prototype.codePointAt`).
pub fn str_code_point_at(s: &str, index: usize) -> Option<u32> {
    match utf16_offset_to_utf8(s, index) {
        Utf16Loc::Boundary(bpos) => s[bpos..].chars().next().map(|c| c as u32),
        Utf16Loc::MidSurrogate { char_start, .. } => {
            let ch = s[char_start..].chars().next()?;
            let mut buf = [0u16; 2];
            ch.encode_utf16(&mut buf);
            Some(buf[1] as u32)
        }
        Utf16Loc::PastEnd => None,
    }
}

/// `String.prototype.slice(start, end)` with UTF-16 code-unit indexing.
pub fn str_slice(s: &str, start: isize, end: Option<isize>) -> String {
    if start >= 0 {
        let from = start as usize;
        if let Some(e) = end {
            if e >= 0 {
                let to = e as usize;
                if from >= to {
                    return String::new();
                }
                let mut out = String::with_capacity((to - from).min(s.len()));
                push_utf16_slice(s, from, to, &mut out);
                return out;
            }
        } else {
            return match utf16_offset_to_utf8(s, from) {
                Utf16Loc::Boundary(b) => String::from(&s[b..]),
                Utf16Loc::MidSurrogate { char_end, .. } => {
                    let mut out = String::with_capacity(3 + (s.len() - char_end));
                    out.push('\u{FFFD}');
                    out.push_str(&s[char_end..]);
                    out
                }
                Utf16Loc::PastEnd => String::new(),
            };
        }
    }
    let len = str_utf16_len(s);
    let from = resolve_index(start, len);
    let to = end.map_or(len, |e| resolve_index(e, len));
    if from >= to {
        return String::new();
    }
    if len == s.len() {
        return String::from(&s[from..to]);
    }
    let mut out = String::with_capacity((to - from).min(s.len()));
    push_utf16_slice(s, from, to, &mut out);
    out
}

/// `String.prototype.substring(start, end)` with UTF-16 code-unit indexing.
pub fn str_substring(s: &str, start: isize, end: Option<isize>) -> String {
    let a = if start < 0 { 0 } else { start as usize };
    let Some(e) = end else {
        return match utf16_offset_to_utf8(s, a) {
            Utf16Loc::Boundary(b) => String::from(&s[b..]),
            Utf16Loc::MidSurrogate { char_end, .. } => {
                let mut out = String::with_capacity(3 + (s.len() - char_end));
                out.push('\u{FFFD}');
                out.push_str(&s[char_end..]);
                out
            }
            Utf16Loc::PastEnd => String::new(),
        };
    };
    let b = if e < 0 { 0 } else { e as usize };
    let (from, to) = if a <= b { (a, b) } else { (b, a) };
    if from >= to {
        return String::new();
    }
    let mut out = String::with_capacity((to - from).min(s.len()));
    push_utf16_slice(s, from, to, &mut out);
    out
}

/// `String.prototype.at(index)` with negative UTF-16 code-unit indexing.
pub fn str_at(s: &str, index: isize) -> Option<String> {
    let idx = if index < 0 {
        let len = str_utf16_len(s);
        let back = index.unsigned_abs();
        if back > len {
            return None;
        }
        len - back
    } else {
        index as usize
    };
    match utf16_offset_to_utf8(s, idx) {
        Utf16Loc::Boundary(b) if b < s.len() => {
            let lead = s.as_bytes()[b];
            if lead < 0x80 {
                Some(String::from(&s[b..b + 1]))
            } else if lead < 0xE0 {
                Some(String::from(&s[b..b + 2]))
            } else if lead < 0xF0 {
                Some(String::from(&s[b..b + 3]))
            } else {
                // High surrogate half of a 4-byte scalar -> U+FFFD
                Some(String::from("\u{FFFD}"))
            }
        }
        Utf16Loc::MidSurrogate { .. } => Some(String::from("\u{FFFD}")),
        Utf16Loc::Boundary(_) | Utf16Loc::PastEnd => None,
    }
}

/// `String.prototype.split(separator, limit)`.
pub fn str_split(s: &str, separator: Option<&str>, limit: Option<usize>) -> Vec<String> {
    let lim = limit.unwrap_or(usize::MAX);
    if lim == 0 {
        return Vec::new();
    }
    let Some(sep) = separator else {
        return vec![String::from(s)];
    };
    if sep.is_empty() {
        let bytes = s.as_bytes();
        if s.is_ascii() {
            let count = bytes.len().min(lim);
            let mut out = Vec::with_capacity(count);
            for i in 0..count {
                out.push(String::from(&s[i..i + 1]));
            }
            return out;
        }
        let mut out = Vec::with_capacity(bytes.len().min(lim));
        for ch in s.chars() {
            if out.len() >= lim {
                break;
            }
            if ch.len_utf16() == 1 {
                let mut buf = [0u8; 4];
                out.push(String::from(ch.encode_utf8(&mut buf)));
            } else {
                // High surrogate -> U+FFFD, then low surrogate -> U+FFFD
                out.push(String::from("\u{FFFD}"));
                if out.len() < lim {
                    out.push(String::from("\u{FFFD}"));
                }
            }
        }
        return out;
    }
    let mut out = Vec::new();
    let mut rest = s;
    while out.len() < lim {
        if let Some(pos) = rest.find(sep) {
            out.push(String::from(&rest[..pos]));
            rest = &rest[pos + sep.len()..];
        } else {
            out.push(String::from(rest));
            break;
        }
    }
    out
}

/// ECMAScript `WhiteSpace` and `LineTerminator` code points (ES2022 §12.2 / §12.3).
#[inline]
fn is_es_whitespace(c: char) -> bool {
    matches!(
        c,
        '\u{0009}' // TAB
        | '\u{000A}' // LF
        | '\u{000B}' // VT
        | '\u{000C}' // FF
        | '\u{000D}' // CR
        | '\u{0020}' // SP
        | '\u{00A0}' // NBSP
        | '\u{1680}'
        | '\u{2000}'..='\u{200A}'
        | '\u{2028}' // LS
        | '\u{2029}' // PS
        | '\u{202F}'
        | '\u{205F}'
        | '\u{3000}'
        | '\u{FEFF}' // BOM
    )
}

/// `String.prototype.trim()`.
#[inline]
pub fn str_trim(s: &str) -> &str {
    str_trim_end(str_trim_start(s))
}

/// `String.prototype.trimStart()`.
#[inline]
pub fn str_trim_start(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
                i += 1;
            } else {
                return &s[i..];
            }
        } else {
            return s[i..].trim_start_matches(is_es_whitespace);
        }
    }
    ""
}

/// `String.prototype.trimEnd()`.
#[inline]
pub fn str_trim_end(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut end = bytes.len();
    while end > 0 {
        let b = bytes[end - 1];
        if b < 0x80 {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
                end -= 1;
            } else {
                return &s[..end];
            }
        } else {
            return s[..end].trim_end_matches(is_es_whitespace);
        }
    }
    ""
}

/// `String.prototype.padStart(targetLength, padString)` (UTF-16 code-unit length).
pub fn str_pad_start(s: &str, target_len: usize, pad_str: &str) -> String {
    let cur_len = str_utf16_len(s);
    if target_len <= cur_len || pad_str.is_empty() {
        return String::from(s);
    }
    let fill_len = target_len - cur_len;
    let pad_u16_len = str_utf16_len(pad_str);
    let full_reps = fill_len / pad_u16_len;
    let rem_u16 = fill_len % pad_u16_len;
    let mut out = String::with_capacity(
        s.len()
            .saturating_add(pad_str.len().saturating_mul(full_reps))
            .saturating_add(rem_u16.saturating_mul(3)),
    );
    for _ in 0..full_reps {
        out.push_str(pad_str);
    }
    if rem_u16 > 0 {
        if pad_u16_len == pad_str.len() {
            out.push_str(&pad_str[..rem_u16]);
        } else {
            push_utf16_slice(pad_str, 0, rem_u16, &mut out);
        }
    }
    out.push_str(s);
    out
}

/// `String.prototype.padEnd(targetLength, padString)` (UTF-16 code-unit length).
pub fn str_pad_end(s: &str, target_len: usize, pad_str: &str) -> String {
    let cur_len = str_utf16_len(s);
    if target_len <= cur_len || pad_str.is_empty() {
        return String::from(s);
    }
    let fill_len = target_len - cur_len;
    let pad_u16_len = str_utf16_len(pad_str);
    let full_reps = fill_len / pad_u16_len;
    let rem_u16 = fill_len % pad_u16_len;
    let mut out = String::with_capacity(
        s.len()
            .saturating_add(pad_str.len().saturating_mul(full_reps))
            .saturating_add(rem_u16.saturating_mul(3)),
    );
    out.push_str(s);
    for _ in 0..full_reps {
        out.push_str(pad_str);
    }
    if rem_u16 > 0 {
        if pad_u16_len == pad_str.len() {
            out.push_str(&pad_str[..rem_u16]);
        } else {
            push_utf16_slice(pad_str, 0, rem_u16, &mut out);
        }
    }
    out
}

/// `String.prototype.replaceAll(searchValue, replaceValue)`.
pub fn str_replace_all(s: &str, search: &str, replacement: &str) -> String {
    if search.is_empty() {
        let char_count = if s.is_ascii() { s.len() } else { s.chars().count() };
        let mut out = String::with_capacity(
            s.len()
                .saturating_add(replacement.len().saturating_mul(char_count.saturating_add(1))),
        );
        out.push_str(replacement);
        for ch in s.chars() {
            out.push(ch);
            out.push_str(replacement);
        }
        return out;
    }
    s.replace(search, replacement)
}

/// `String.prototype.startsWith(searchString, position)` (UTF-16 position).
pub fn str_starts_with(s: &str, search: &str, position: usize) -> bool {
    if search.is_empty() {
        return true;
    }
    if position == 0 {
        return s.as_bytes().starts_with(search.as_bytes());
    }
    // Valid UTF-8 `search` can only match starting at a UTF-8 char boundary.
    match utf16_offset_to_utf8(s, position) {
        Utf16Loc::Boundary(bpos) => s.as_bytes()[bpos..].starts_with(search.as_bytes()),
        Utf16Loc::MidSurrogate { .. } | Utf16Loc::PastEnd => false,
    }
}

/// `String.prototype.endsWith(searchString, endPosition)` (UTF-16 end position).
pub fn str_ends_with(s: &str, search: &str, end_position: Option<usize>) -> bool {
    if search.is_empty() {
        return true;
    }
    let Some(end_u16) = end_position else {
        return s.as_bytes().ends_with(search.as_bytes());
    };
    // Valid UTF-8 `search` can never end on a lone high surrogate (MidSurrogate).
    match utf16_offset_to_utf8(s, end_u16) {
        Utf16Loc::Boundary(bend) => s.as_bytes()[..bend].ends_with(search.as_bytes()),
        Utf16Loc::PastEnd => s.as_bytes().ends_with(search.as_bytes()),
        Utf16Loc::MidSurrogate { .. } => false,
    }
}

/// `String.prototype.includes(searchString, position)` (UTF-16 position).
pub fn str_includes(s: &str, search: &str, position: usize) -> bool {
    if search.is_empty() {
        return true;
    }
    if position == 0 {
        return s.contains(search);
    }
    match utf16_offset_to_utf8(s, position) {
        Utf16Loc::Boundary(bpos) => s[bpos..].contains(search),
        Utf16Loc::MidSurrogate { char_end, .. } => s[char_end..].contains(search),
        Utf16Loc::PastEnd => false,
    }
}

// ============================================================================
// Full RFC 8259 JSON.parse & JSON.stringify
// ============================================================================

/// Maximum allowed nesting depth for JSON parsing and stringification.
pub const MAX_JSON_DEPTH: usize = 128;

/// `JSON.parse(text)` (RFC 8259 compliant, surrogate pair decoding, depth limit 128).
pub fn json_parse(input: &str) -> Result<JsVal, JsError> {
    let mut parser = JsonParser::new(input);
    parser.skip_ws();
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos < parser.bytes.len() {
        return Err(JsError::SyntaxError(format!(
            "Unexpected token at byte {}",
            parser.pos
        )));
    }
    Ok(val)
}

/// `JSON.parse(text, reviver)` with bottom-up post-order reviver walk.
pub fn json_parse_with_reviver<F>(input: &str, mut reviver: F) -> Result<JsVal, JsError>
where
    F: FnMut(&str, JsVal) -> JsVal,
{
    let root = json_parse(input)?;
    Ok(revive_walk("", root, &mut reviver))
}

fn revive_walk<F>(key: &str, val: JsVal, reviver: &mut F) -> JsVal
where
    F: FnMut(&str, JsVal) -> JsVal,
{
    let transformed = match val {
        JsVal::Array(items) => {
            let mut new_items = Vec::with_capacity(items.len());
            let mut buf = [0u8; 24];
            for (i, item) in items.into_iter().enumerate() {
                let k = format_usize_into(i, &mut buf);
                new_items.push(revive_walk(k, item, reviver));
            }
            JsVal::Array(new_items)
        }
        JsVal::Object(obj) => {
            let mut new_obj = JsObject::with_id_and_capacity(obj.id, obj.live_len);
            for (k, d) in obj.entries.into_iter().flatten() {
                let revived = revive_walk(&k, d.value, reviver);
                if !matches!(revived, JsVal::Undefined) {
                    let _ = new_obj.set(k, revived);
                }
            }
            JsVal::Object(new_obj)
        }
        other => other,
    };
    reviver(key, transformed)
}

/// Scan forward in `bytes[start..]` for the first JSON string stop byte:
/// any unescaped control byte (`< 0x20`), closing quote (`"`), or backslash (`\`).
/// Returns `bytes.len()` if none is found. Because every stop byte is ASCII (`< 0x80`),
/// the returned index is always a valid UTF-8 char boundary in the backing `&str`.
#[inline]
fn find_json_string_stop(bytes: &[u8], start: usize) -> usize {
    const LO_01: u64 = 0x0101_0101_0101_0101;
    const LO_20: u64 = 0x2020_2020_2020_2020;
    const HI_80: u64 = 0x8080_8080_8080_8080;
    const QUOT: u64 = 0x2222_2222_2222_2222;
    const BSLH: u64 = 0x5C5C_5C5C_5C5C_5C5C;

    let mut pos = start;
    let len = bytes.len();
    while pos + 8 <= len {
        let w = u64::from_le_bytes([
            bytes[pos],
            bytes[pos + 1],
            bytes[pos + 2],
            bytes[pos + 3],
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]);
        let lt20 = w.wrapping_sub(LO_20) & !w;
        let q = w ^ QUOT;
        let has_q = q.wrapping_sub(LO_01) & !q;
        let s = w ^ BSLH;
        let has_s = s.wrapping_sub(LO_01) & !s;
        let mask = (lt20 | has_q | has_s) & HI_80;
        if mask != 0 {
            return pos + ((mask.trailing_zeros() as usize) >> 3);
        }
        pos += 8;
    }
    while pos < len {
        let b = bytes[pos];
        if b < 0x20 || b == b'"' || b == b'\\' {
            return pos;
        }
        pos += 1;
    }
    len
}

struct JsonParser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    #[inline]
    fn skip_ws(&mut self) {
        let bytes = self.bytes;
        let len = bytes.len();
        let mut p = self.pos;
        while p < len && matches!(bytes[p], b' ' | b'\t' | b'\n' | b'\r') {
            p += 1;
        }
        self.pos = p;
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsVal, JsError> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| JsError::SyntaxError(String::from("Unexpected end of JSON input")))?;
        match b {
            b'n' => self.parse_literal(b"null", JsVal::Null),
            b't' => self.parse_literal(b"true", JsVal::Bool(true)),
            b'f' => self.parse_literal(b"false", JsVal::Bool(false)),
            b'"' => self.parse_string().map(JsVal::Str),
            b'[' => self.parse_array(depth),
            b'{' => self.parse_object(depth),
            b'-' | b'0'..=b'9' => self.parse_number().map(JsVal::Number),
            _ => Err(JsError::SyntaxError(format!(
                "Unexpected character '{}' at byte {}",
                b as char, self.pos
            ))),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], val: JsVal) -> Result<JsVal, JsError> {
        if self.bytes[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(val)
        } else {
            Err(JsError::SyntaxError(format!(
                "Invalid literal at byte {}",
                self.pos
            )))
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsVal, JsError> {
        if depth >= MAX_JSON_DEPTH {
            return Err(JsError::RangeError(String::from(
                "Maximum JSON nesting depth exceeded",
            )));
        }
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsVal::Array(items));
        }
        loop {
            let v = self.parse_value(depth + 1)?;
            items.push(v);
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => continue,
                Some(b']') => return Ok(JsVal::Array(items)),
                _ => {
                    return Err(JsError::SyntaxError(format!(
                        "Expected ',' or ']' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsVal, JsError> {
        if depth >= MAX_JSON_DEPTH {
            return Err(JsError::RangeError(String::from(
                "Maximum JSON nesting depth exceeded",
            )));
        }
        self.pos += 1; // '{'
        self.skip_ws();
        let mut obj = JsObject::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsVal::Object(obj));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(JsError::SyntaxError(format!(
                    "Expected property name string at byte {}",
                    self.pos
                )));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next_byte() != Some(b':') {
                return Err(JsError::SyntaxError(format!(
                    "Expected ':' after property name at byte {}",
                    self.pos
                )));
            }
            let val = self.parse_value(depth + 1)?;
            let _ = obj.set(key, val);
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => continue,
                Some(b'}') => return Ok(JsVal::Object(obj)),
                _ => {
                    return Err(JsError::SyntaxError(format!(
                        "Expected ',' or '}}' at byte {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, JsError> {
        self.pos += 1; // opening '"' (ASCII boundary)
        let mut out = String::new();
        let mut has_escapes = false;
        let mut span_start = self.pos;

        while self.pos < self.bytes.len() {
            let stop = find_json_string_stop(self.bytes, self.pos);
            self.pos = stop;
            if stop >= self.bytes.len() {
                break;
            }
            let b = self.bytes[stop];
            match b {
                b'"' => {
                    if !has_escapes {
                        let s = String::from(&self.input[span_start..stop]);
                        self.pos = stop + 1;
                        return Ok(s);
                    }
                    if span_start < stop {
                        out.push_str(&self.input[span_start..stop]);
                    }
                    self.pos = stop + 1;
                    return Ok(out);
                }
                b'\\' => {
                    if !has_escapes {
                        has_escapes = true;
                        out.reserve((stop - span_start).saturating_add(16));
                    }
                    if span_start < stop {
                        out.push_str(&self.input[span_start..stop]);
                    }
                    self.pos = stop + 1;
                    let esc = self.next_byte().ok_or_else(|| {
                        JsError::SyntaxError(String::from("Unterminated escape sequence"))
                    })?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // High surrogate: check for trailing \uXXXX low surrogate
                                if self.bytes[self.pos..].starts_with(b"\\u") {
                                    let saved = self.pos;
                                    self.pos += 2;
                                    let low = self.parse_hex4()?;
                                    if (0xDC00..=0xDFFF).contains(&low) {
                                        let scalar = 0x10000
                                            + (((code as u32) - 0xD800) << 10)
                                            + ((low as u32) - 0xDC00);
                                        if let Some(ch) = char::from_u32(scalar) {
                                            out.push(ch);
                                        } else {
                                            out.push('\u{FFFD}');
                                        }
                                    } else {
                                        self.pos = saved;
                                        out.push('\u{FFFD}');
                                    }
                                } else {
                                    out.push('\u{FFFD}');
                                }
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                out.push('\u{FFFD}');
                            } else if let Some(ch) = char::from_u32(code as u32) {
                                out.push(ch);
                            } else {
                                out.push('\u{FFFD}');
                            }
                        }
                        _ => {
                            return Err(JsError::SyntaxError(format!(
                                "Invalid escape sequence '\\{}'",
                                esc as char
                            )))
                        }
                    }
                    span_start = self.pos;
                }
                0x00..=0x1F => {
                    return Err(JsError::SyntaxError(format!(
                        "Unescaped control character 0x{:02X} in JSON string",
                        b
                    )))
                }
                _ => unreachable!("find_json_string_stop only stops on <0x20, '\"', or '\\\\'"),
            }
        }
        Err(JsError::SyntaxError(String::from(
            "Unterminated JSON string",
        )))
    }

    #[inline]
    fn parse_hex4(&mut self) -> Result<u16, JsError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(JsError::SyntaxError(String::from(
                "Incomplete \\uXXXX escape",
            )));
        }
        let d0 = HEX_DECODE_LUT[self.bytes[self.pos] as usize];
        let d1 = HEX_DECODE_LUT[self.bytes[self.pos + 1] as usize];
        let d2 = HEX_DECODE_LUT[self.bytes[self.pos + 2] as usize];
        let d3 = HEX_DECODE_LUT[self.bytes[self.pos + 3] as usize];
        if ((d0 | d1 | d2 | d3) & 0xF0) != 0 {
            return Err(JsError::SyntaxError(String::from(
                "Invalid hex digit in \\uXXXX escape",
            )));
        }
        self.pos += 4;
        Ok(((d0 as u16) << 12) | ((d1 as u16) << 8) | ((d2 as u16) << 4) | (d3 as u16))
    }

    fn parse_number(&mut self) -> Result<f64, JsError> {
        let bytes = self.bytes;
        let len = bytes.len();
        let start = self.pos;
        let mut p = start;
        let neg = if p < len && bytes[p] == b'-' {
            p += 1;
            true
        } else {
            false
        };
        if p >= len {
            return Err(JsError::SyntaxError(format!(
                "Invalid number at byte {}",
                start
            )));
        }
        let mut acc: u64 = 0;
        let mut digits: usize = 1;
        match bytes[p] {
            b'0' => {
                p += 1;
                if p < len && bytes[p].is_ascii_digit() {
                    self.pos = p;
                    return Err(JsError::SyntaxError(String::from(
                        "Leading zeros are not permitted in JSON numbers",
                    )));
                }
            }
            b'1'..=b'9' => {
                acc = (bytes[p] - b'0') as u64;
                p += 1;
                while p < len && bytes[p].is_ascii_digit() {
                    if digits < 16 {
                        acc = acc * 10 + (bytes[p] - b'0') as u64;
                    }
                    digits += 1;
                    p += 1;
                }
            }
            _ => {
                self.pos = p;
                return Err(JsError::SyntaxError(format!(
                    "Invalid number at byte {}",
                    start
                )));
            }
        }
        // Fast exact-integer path: all integers up to 15 digits (< 10^15 < 2^53) are
        // bit-exact in IEEE-754 f64; preserves -0.0 sign bit.
        let has_frac_or_exp = p < len && matches!(bytes[p], b'.' | b'e' | b'E');
        if !has_frac_or_exp && digits <= 15 {
            self.pos = p;
            return Ok(if neg {
                if acc == 0 {
                    -0.0
                } else {
                    -(acc as f64)
                }
            } else {
                acc as f64
            });
        }
        if p < len && bytes[p] == b'.' {
            p += 1;
            if p >= len || !bytes[p].is_ascii_digit() {
                self.pos = p;
                return Err(JsError::SyntaxError(String::from(
                    "Expected digit after decimal point",
                )));
            }
            while p < len && bytes[p].is_ascii_digit() {
                p += 1;
            }
        }
        if p < len && matches!(bytes[p], b'e' | b'E') {
            p += 1;
            if p < len && matches!(bytes[p], b'+' | b'-') {
                p += 1;
            }
            if p >= len || !bytes[p].is_ascii_digit() {
                self.pos = p;
                return Err(JsError::SyntaxError(String::from(
                    "Expected digit in exponent",
                )));
            }
            while p < len && bytes[p].is_ascii_digit() {
                p += 1;
            }
        }
        self.pos = p;
        let num_str = &self.input[start..p];
        num_str
            .parse::<f64>()
            .map_err(|_| JsError::SyntaxError(format!("Invalid number '{}'", num_str)))
    }
}

/// `JSON.stringify(value, null, space)`.
pub fn json_stringify(val: &JsVal, space: Option<&str>) -> Result<Option<String>, JsError> {
    json_stringify_with_replacer::<fn(&str, &JsVal) -> JsVal>(val, None, space)
}

/// `JSON.stringify(value, replacer, space)` with cycle detection, optional replacer, and indentation.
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
    let mut active_ids = Vec::new();
    let replaced_root;
    let root_val = match replacer.as_mut() {
        Some(f) => {
            replaced_root = f("", val);
            &replaced_root
        }
        None => val,
    };
    let mut out = String::with_capacity(64);
    let written = stringify_val(
        root_val,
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
    active_ids: &mut Vec<u64>,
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
                push_js_number(*n, out);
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
            let mut key_buf = [0u8; 24];
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if !gap.is_empty() {
                    out.push('\n');
                    push_indent(out, gap, depth + 1);
                }
                let replaced;
                let effective = match replacer.as_mut() {
                    Some(f) => {
                        let key_str = format_usize_into(i, &mut key_buf);
                        replaced = f(key_str, item);
                        &replaced
                    }
                    None => item,
                };
                if !stringify_val(effective, replacer, gap, depth + 1, active_ids, out)? {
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
            if obj.id != 0 {
                if active_ids.contains(&obj.id) {
                    return Err(JsError::TypeError(String::from(
                        "Converting circular structure to JSON",
                    )));
                }
                active_ids.push(obj.id);
            }
            let mut wrote_any = false;
            let res = obj.try_for_each_enumerable(|k, d| {
                let replaced;
                let effective = match replacer.as_mut() {
                    Some(f) => {
                        replaced = f(k, &d.value);
                        &replaced
                    }
                    None => &d.value,
                };
                if depth < MAX_JSON_DEPTH
                    && matches!(effective, JsVal::Undefined | JsVal::Symbol(_, _))
                {
                    return Ok(());
                }
                let before_entry = out.len();
                if !wrote_any {
                    out.push('{');
                } else {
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
                if stringify_val(effective, replacer, gap, depth + 1, active_ids, out)? {
                    wrote_any = true;
                } else {
                    out.truncate(before_entry);
                }
                Ok(())
            });
            if obj.id != 0 {
                active_ids.pop();
            }
            res?;
            if !wrote_any {
                out.push_str("{}");
                return Ok(true);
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

#[inline]
fn push_indent(out: &mut String, gap: &str, depth: usize) {
    for _ in 0..depth {
        out.push_str(gap);
    }
}

/// SWAR-accelerated JSON string serializer: copies unescaped spans in bulk via
/// `find_json_string_stop` (8 bytes/iter) with zero `format!` allocations.
fn write_json_escaped_string(s: &str, out: &mut String) {
    let bytes = s.as_bytes();
    out.reserve(bytes.len() + 2);
    out.push('"');
    let mut pos = 0usize;
    while pos < bytes.len() {
        let stop = find_json_string_stop(bytes, pos);
        if stop > pos {
            out.push_str(&s[pos..stop]);
        }
        if stop >= bytes.len() {
            break;
        }
        let b = bytes[stop];
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            0x0C => out.push_str("\\f"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            _ => {
                let esc = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX_LOWER[(b >> 4) as usize],
                    HEX_LOWER[(b & 0x0F) as usize],
                ];
                if let Ok(es) = core::str::from_utf8(&esc) {
                    out.push_str(es);
                }
            }
        }
        pos = stop + 1;
    }
    out.push('"');
}

// ============================================================================
// Web Platform Builtin 1: WHATWG URL & URLSearchParams
// ============================================================================

/// Percent-encode a string (RFC 3986 unreserved characters preserved).
pub fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    percent_encode_into(input, &mut out);
    out
}

fn percent_encode_into(input: &str, out: &mut String) {
    let bytes = input.as_bytes();
    let mut span = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if !(b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~')) {
            if span < i {
                out.push_str(&input[span..i]);
            }
            let enc = [b'%', HEX_UPPER[(b >> 4) as usize], HEX_UPPER[(b & 0x0F) as usize]];
            if let Ok(es) = core::str::from_utf8(&enc) {
                out.push_str(es);
            }
            span = i + 1;
        }
    }
    if span < bytes.len() {
        out.push_str(&input[span..]);
    }
}

/// Percent-encode for `application/x-www-form-urlencoded` (spaces become `+`).
pub fn form_urlencoded_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    form_urlencoded_encode_into(input, &mut out);
    out
}

fn form_urlencoded_encode_into(input: &str, out: &mut String) {
    let bytes = input.as_bytes();
    let mut span = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b.is_ascii_alphanumeric() || matches!(b, b'*' | b'-' | b'.' | b'_') {
            continue;
        }
        if span < i {
            out.push_str(&input[span..i]);
        }
        if b == b' ' {
            out.push('+');
        } else {
            let enc = [b'%', HEX_UPPER[(b >> 4) as usize], HEX_UPPER[(b & 0x0F) as usize]];
            if let Ok(es) = core::str::from_utf8(&enc) {
                out.push_str(es);
            }
        }
        span = i + 1;
    }
    if span < bytes.len() {
        out.push_str(&input[span..]);
    }
}

/// Percent-decode a string (returns `UriError` on malformed `%XX` or invalid UTF-8).
pub fn percent_decode(input: &str) -> Result<String, JsError> {
    percent_decode_inner(input, false)
}

/// Decode `application/x-www-form-urlencoded` (`+` becomes space).
pub fn form_urlencoded_decode(input: &str) -> Result<String, JsError> {
    percent_decode_inner(input, true)
}

fn percent_decode_inner(input: &str, plus_as_space: bool) -> Result<String, JsError> {
    let bytes = input.as_bytes();
    // Fast path: scan for first '%' or '+' before allocating decode buffer.
    let first_special = if plus_as_space {
        bytes.iter().position(|&b| b == b'%' || b == b'+')
    } else {
        bytes.iter().position(|&b| b == b'%')
    };
    let Some(mut i) = first_special else {
        return Ok(String::from(input));
    };
    let mut out = Vec::with_capacity(bytes.len());
    out.extend_from_slice(&bytes[..i]);
    let mut span = i;
    while i < bytes.len() {
        let b = bytes[i];
        if plus_as_space && b == b'+' {
            if span < i {
                out.extend_from_slice(&bytes[span..i]);
            }
            out.push(b' ');
            i += 1;
            span = i;
        } else if b == b'%' {
            if span < i {
                out.extend_from_slice(&bytes[span..i]);
            }
            if i + 2 >= bytes.len() {
                return Err(JsError::UriError(String::from("Incomplete percent-encoding")));
            }
            let hi = HEX_DECODE_LUT[bytes[i + 1] as usize];
            let lo = HEX_DECODE_LUT[bytes[i + 2] as usize];
            if ((hi | lo) & 0xF0) != 0 {
                return Err(JsError::UriError(String::from("Invalid percent-encoding")));
            }
            out.push((hi << 4) | lo);
            i += 3;
            span = i;
        } else {
            i += 1;
        }
    }
    if span < bytes.len() {
        out.extend_from_slice(&bytes[span..]);
    }
    String::from_utf8(out).map_err(|_| JsError::UriError(String::from("Invalid UTF-8 in URI")))
}

/// WHATWG `URLSearchParams`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UrlSearchParams {
    params: Vec<(String, String)>,
}

impl UrlSearchParams {
    pub fn new() -> Self {
        Self { params: Vec::new() }
    }

    pub fn parse(query: &str) -> Self {
        let stripped = query.strip_prefix('?').unwrap_or(query);
        let mut params = Vec::new();
        if stripped.is_empty() {
            return Self { params };
        }
        for pair in stripped.split('&') {
            if pair.is_empty() {
                continue;
            }
            let (raw_k, raw_v) = match pair.find('=') {
                Some(idx) => (&pair[..idx], &pair[idx + 1..]),
                None => (pair, ""),
            };
            let k = form_urlencoded_decode(raw_k).unwrap_or_else(|_| String::from(raw_k));
            let v = form_urlencoded_decode(raw_v).unwrap_or_else(|_| String::from(raw_v));
            params.push((k, v));
        }
        Self { params }
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        self.params
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    pub fn get_all(&self, name: &str) -> Vec<&str> {
        self.params
            .iter()
            .filter(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
            .collect()
    }

    pub fn has(&self, name: &str) -> bool {
        self.params.iter().any(|(k, _)| k == name)
    }

    pub fn append(&mut self, name: impl Into<String>, value: impl Into<String>) {
        self.params.push((name.into(), value.into()));
    }

    pub fn set(&mut self, name: impl Into<String>, value: impl Into<String>) {
        let name_str = name.into();
        let val_str = value.into();
        let mut found = false;
        let mut i = 0;
        while i < self.params.len() {
            if self.params[i].0 == name_str {
                if !found {
                    self.params[i].1 = val_str.clone();
                    found = true;
                    i += 1;
                } else {
                    self.params.remove(i);
                }
            } else {
                i += 1;
            }
        }
        if !found {
            self.params.push((name_str, val_str));
        }
    }

    pub fn delete(&mut self, name: &str) {
        self.params.retain(|(k, _)| k != name);
    }

    /// Stable sort by UTF-16 code unit order of parameter names (WHATWG spec).
    pub fn sort(&mut self) {
        self.params
            .sort_by(|a, b| cmp_utf16_bytes(a.0.as_bytes(), b.0.as_bytes()));
    }

    pub fn entries(&self) -> &[(String, String)] {
        &self.params
    }

    pub fn len(&self) -> usize {
        self.params.len()
    }

    pub fn is_empty(&self) -> bool {
        self.params.is_empty()
    }

    pub fn to_query_string(&self) -> String {
        let est: usize = self
            .params
            .iter()
            .map(|(k, v)| k.len() + v.len() + 2)
            .sum();
        let mut out = String::with_capacity(est);
        for (i, (k, v)) in self.params.iter().enumerate() {
            if i > 0 {
                out.push('&');
            }
            form_urlencoded_encode_into(k, &mut out);
            out.push('=');
            form_urlencoded_encode_into(v, &mut out);
        }
        out
    }
}

/// WHATWG `URL` parser and serializer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Url {
    pub scheme: String,
    pub username: String,
    pub password: String,
    pub host: String,
    pub port: Option<u16>,
    pub path: String,
    pub query: Option<String>,
    pub fragment: Option<String>,
}

fn default_port_for_scheme(scheme: &str) -> Option<u16> {
    match scheme {
        "http" | "ws" => Some(80),
        "https" | "wss" => Some(443),
        "ftp" => Some(21),
        _ => None,
    }
}

impl Url {
    /// Parse an absolute URL.
    pub fn parse(input: &str) -> Result<Self, JsError> {
        let trimmed = input.trim();
        let colon = trimmed
            .find(':')
            .ok_or_else(|| JsError::TypeError(format!("Invalid URL: '{}'", input)))?;
        let raw_scheme = &trimmed[..colon];
        if raw_scheme.is_empty()
            || !raw_scheme.as_bytes()[0].is_ascii_alphabetic()
            || !raw_scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
        {
            return Err(JsError::TypeError(format!(
                "Invalid URL scheme: '{}'",
                raw_scheme
            )));
        }
        let scheme = raw_scheme.to_ascii_lowercase();
        let after_colon = &trimmed[colon + 1..];

        // Extract fragment
        let (before_frag, fragment) = match after_colon.find('#') {
            Some(idx) => (&after_colon[..idx], Some(String::from(&after_colon[idx + 1..]))),
            None => (after_colon, None),
        };
        // Extract query
        let (before_query, query) = match before_frag.find('?') {
            Some(idx) => (&before_frag[..idx], Some(String::from(&before_frag[idx + 1..]))),
            None => (before_frag, None),
        };

        let (username, password, host, port, raw_path) =
            if let Some(after_slashes) = before_query.strip_prefix("//") {
                let auth_end = after_slashes.find('/').unwrap_or(after_slashes.len());
                let authority = &after_slashes[..auth_end];
                let path_part = &after_slashes[auth_end..];
                let (user, pass, host_port) = match authority.rfind('@') {
                    Some(at) => {
                        let userinfo = &authority[..at];
                        let hp = &authority[at + 1..];
                        match userinfo.find(':') {
                            Some(c) => (&userinfo[..c], &userinfo[c + 1..], hp),
                            None => (userinfo, "", hp),
                        }
                    }
                    None => ("", "", authority),
                };
                let (h, p) = parse_host_port(host_port, &scheme)?;
                (
                    String::from(user),
                    String::from(pass),
                    h,
                    p,
                    if path_part.is_empty() { "/" } else { path_part },
                )
            } else {
                (
                    String::new(),
                    String::new(),
                    String::new(),
                    None,
                    before_query,
                )
            };

        let path = if !host.is_empty() || raw_path.starts_with('/') {
            normalize_path(raw_path)
        } else {
            String::from(raw_path)
        };

        Ok(Url {
            scheme,
            username,
            password,
            host,
            port,
            path,
            query,
            fragment,
        })
    }

    /// Resolve `input` relative to `base` (WHATWG / RFC 3986 resolution).
    pub fn parse_with_base(input: &str, base: &Url) -> Result<Self, JsError> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            let mut u = base.clone();
            u.fragment = None;
            return Ok(u);
        }
        // Check if input has a valid scheme
        if let Some(colon) = trimmed.find(':') {
            let candidate = &trimmed[..colon];
            if !candidate.is_empty()
                && candidate.as_bytes()[0].is_ascii_alphabetic()
                && candidate
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
            {
                return Url::parse(trimmed);
            }
        }
        // Scheme-relative URL: //host/path
        if trimmed.starts_with("//") {
            return Url::parse(&format!("{}:{}", base.scheme, trimmed));
        }
        // Fragment-only
        if let Some(frag) = trimmed.strip_prefix('#') {
            let mut u = base.clone();
            u.fragment = Some(String::from(frag));
            return Ok(u);
        }
        // Query-only
        if let Some(rest) = trimmed.strip_prefix('?') {
            let (q, f) = match rest.find('#') {
                Some(idx) => (&rest[..idx], Some(String::from(&rest[idx + 1..]))),
                None => (rest, None),
            };
            let mut u = base.clone();
            u.query = Some(String::from(q));
            u.fragment = f;
            return Ok(u);
        }
        // Split path, query, fragment
        let (before_frag, fragment) = match trimmed.find('#') {
            Some(idx) => (&trimmed[..idx], Some(String::from(&trimmed[idx + 1..]))),
            None => (trimmed, None),
        };
        let (rel_path, query) = match before_frag.find('?') {
            Some(idx) => (&before_frag[..idx], Some(String::from(&before_frag[idx + 1..]))),
            None => (before_frag, None),
        };
        let merged_path = if rel_path.starts_with('/') {
            normalize_path(rel_path)
        } else {
            let base_dir = match base.path.rfind('/') {
                Some(idx) => &base.path[..=idx],
                None => "/",
            };
            normalize_path(&format!("{}{}", base_dir, rel_path))
        };
        let mut u = base.clone();
        u.path = merged_path;
        u.query = query;
        u.fragment = fragment;
        Ok(u)
    }

    pub fn origin(&self) -> String {
        if self.host.is_empty() {
            return String::from("null");
        }
        let mut out = String::with_capacity(self.scheme.len() + 3 + self.host.len() + 6);
        out.push_str(&self.scheme);
        out.push_str("://");
        out.push_str(&self.host);
        if let Some(p) = self.port {
            out.push(':');
            let mut buf = [0u8; 24];
            out.push_str(format_usize_into(p as usize, &mut buf));
        }
        out
    }

    pub fn href(&self) -> String {
        let est = self.scheme.len()
            + 3
            + self.username.len()
            + self.password.len()
            + self.host.len()
            + self.path.len()
            + self.query.as_ref().map_or(0, |q| q.len() + 1)
            + self.fragment.as_ref().map_or(0, |f| f.len() + 1)
            + 8;
        let mut out = String::with_capacity(est);
        out.push_str(&self.scheme);
        out.push(':');
        if !self.host.is_empty() {
            out.push_str("//");
            if !self.username.is_empty() || !self.password.is_empty() {
                out.push_str(&self.username);
                if !self.password.is_empty() {
                    out.push(':');
                    out.push_str(&self.password);
                }
                out.push('@');
            }
            out.push_str(&self.host);
            if let Some(p) = self.port {
                out.push(':');
                let mut buf = [0u8; 24];
                out.push_str(format_usize_into(p as usize, &mut buf));
            }
        }
        out.push_str(&self.path);
        if let Some(q) = &self.query {
            out.push('?');
            out.push_str(q);
        }
        if let Some(f) = &self.fragment {
            out.push('#');
            out.push_str(f);
        }
        out
    }

    pub fn search_params(&self) -> UrlSearchParams {
        match &self.query {
            Some(q) => UrlSearchParams::parse(q),
            None => UrlSearchParams::new(),
        }
    }

    pub fn set_search_params(&mut self, params: &UrlSearchParams) {
        if params.is_empty() {
            self.query = None;
        } else {
            self.query = Some(params.to_query_string());
        }
    }
}

fn parse_host_port(host_port: &str, scheme: &str) -> Result<(String, Option<u16>), JsError> {
    if host_port.is_empty() {
        return Err(JsError::TypeError(String::from("Missing host in URL")));
    }
    let (raw_host, raw_port) = if host_port.starts_with('[') {
        // IPv6 literal
        let close = host_port
            .find(']')
            .ok_or_else(|| JsError::TypeError(String::from("Unterminated IPv6 host")))?;
        let h = &host_port[..=close];
        let rest = &host_port[close + 1..];
        if rest.is_empty() {
            (h, None)
        } else if let Some(p_str) = rest.strip_prefix(':') {
            (h, Some(p_str))
        } else {
            return Err(JsError::TypeError(String::from("Invalid IPv6 host/port")));
        }
    } else if let Some(colon) = host_port.rfind(':') {
        (&host_port[..colon], Some(&host_port[colon + 1..]))
    } else {
        (host_port, None)
    };

    let host = raw_host.to_ascii_lowercase();
    let port = match raw_port {
        None | Some("") => None,
        Some(p_str) => {
            let p = p_str
                .parse::<u16>()
                .map_err(|_| JsError::TypeError(format!("Invalid URL port: '{}'", p_str)))?;
            if default_port_for_scheme(scheme) == Some(p) {
                None
            } else {
                Some(p)
            }
        }
    };
    Ok((host, port))
}

fn normalize_path(raw: &str) -> String {
    let trailing_slash = raw.ends_with('/') || raw.ends_with("/.") || raw.ends_with("/..");
    let mut segments: Vec<&str> = Vec::new();
    for seg in raw.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                segments.pop();
            }
            s => segments.push(s),
        }
    }
    if segments.is_empty() {
        return String::from("/");
    }
    let mut out = String::with_capacity(raw.len() + 1);
    for s in segments {
        out.push('/');
        out.push_str(s);
    }
    if trailing_slash && !out.ends_with('/') {
        out.push('/');
    }
    out
}

// ============================================================================
// Web Platform Builtin 2: TextEncoder & TextDecoder (WHATWG Encoding)
// ============================================================================

/// WHATWG `TextEncoder` (UTF-8).
#[derive(Clone, Copy, Debug, Default)]
pub struct TextEncoder;

impl TextEncoder {
    pub const fn new() -> Self {
        Self
    }

    pub fn encoding(&self) -> &'static str {
        "utf-8"
    }

    pub fn encode(&self, input: &str) -> Vec<u8> {
        input.as_bytes().to_vec()
    }

    /// Encodes as many complete UTF-8 scalar values as fit into `dest`.
    /// Returns `(read_utf16_units, written_bytes)`.
    pub fn encode_into(&self, input: &str, dest: &mut [u8]) -> (usize, usize) {
        let mut written = input.len().min(dest.len());
        while written > 0 && !input.is_char_boundary(written) {
            written -= 1;
        }
        dest[..written].copy_from_slice(&input.as_bytes()[..written]);
        (str_utf16_len(&input[..written]), written)
    }
}

/// WHATWG `TextDecoder` (UTF-8 with replacement char `U+FFFD` & fatal mode).
#[derive(Clone, Copy, Debug, Default)]
pub struct TextDecoder {
    pub fatal: bool,
    pub ignore_bom: bool,
}

impl TextDecoder {
    pub const fn new(fatal: bool, ignore_bom: bool) -> Self {
        Self { fatal, ignore_bom }
    }

    pub fn encoding(&self) -> &'static str {
        "utf-8"
    }

    /// Decodes UTF-8 bytes per WHATWG Encoding Standard §8.1.1.
    /// Fast-paths valid UTF-8 via `core::str::from_utf8` (single bulk copy) and uses
    /// Unicode/WHATWG maximal-subpart `Utf8Error::error_len()` on ill-formed byte sequences.
    pub fn decode(&self, input: &[u8]) -> Result<String, JsError> {
        let bytes = if !self.ignore_bom && input.starts_with(&[0xEF, 0xBB, 0xBF]) {
            &input[3..]
        } else {
            input
        };
        match core::str::from_utf8(bytes) {
            Ok(valid) => Ok(String::from(valid)),
            Err(first_err) => {
                if self.fatal {
                    return Err(JsError::TypeError(String::from(
                        "The encoded data was not valid UTF-8",
                    )));
                }
                let mut out = String::with_capacity(bytes.len() + 3);
                let mut rest = bytes;
                let mut err = first_err;
                loop {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(valid) = core::str::from_utf8(&rest[..valid_up_to]) {
                            out.push_str(valid);
                        }
                    }
                    out.push('\u{FFFD}');
                    match err.error_len() {
                        Some(skip) => {
                            rest = &rest[valid_up_to + skip..];
                            if rest.is_empty() {
                                break;
                            }
                            match core::str::from_utf8(rest) {
                                Ok(valid) => {
                                    out.push_str(valid);
                                    break;
                                }
                                Err(next_err) => err = next_err,
                            }
                        }
                        None => break,
                    }
                }
                Ok(out)
            }
        }
    }
}

// ============================================================================
// Web Platform Builtin 3: Base64 (`btoa` / `atob`)
// ============================================================================

const B64_DECODE_LUT: [u8; 256] = {
    let mut lut = [0xFFu8; 256];
    let mut i = b'A';
    while i <= b'Z' {
        lut[i as usize] = i - b'A';
        i += 1;
    }
    let mut i = b'a';
    while i <= b'z' {
        lut[i as usize] = i - b'a' + 26;
        i += 1;
    }
    let mut i = b'0';
    while i <= b'9' {
        lut[i as usize] = i - b'0' + 52;
        i += 1;
    }
    lut[b'+' as usize] = 62;
    lut[b'/' as usize] = 63;
    lut
};

#[cold]
fn invalid_b64_chunk_error(chunk: &[u8]) -> JsError {
    for &b in chunk {
        if b == b'=' {
            return JsError::RangeError(String::from(
                "Unexpected '=' inside Base64 payload",
            ));
        }
        if B64_DECODE_LUT[b as usize] == 0xFF {
            return JsError::RangeError(format!("Invalid Base64 character '{}'", b as char));
        }
    }
    JsError::RangeError(String::from("Invalid Base64 input"))
}

/// Standard RFC 4648 Base64 encoding with `=` padding.
pub fn base64_encode(input: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(input)
}

/// Strict Base64 decoding with ASCII whitespace stripping and padding validation.
pub fn base64_decode(input: &str) -> Result<Vec<u8>, JsError> {
    let raw = input.as_bytes();
    // Avoid allocating a cleaned copy when no WHATWG ASCII whitespace is present.
    let cleaned_owned: Vec<u8>;
    let cleaned: &[u8] = if raw
        .iter()
        .any(|&b| matches!(b, b'\t' | b'\n' | b'\x0C' | b'\r' | b' '))
    {
        cleaned_owned = raw
            .iter()
            .copied()
            .filter(|&b| !matches!(b, b'\t' | b'\n' | b'\x0C' | b'\r' | b' '))
            .collect();
        &cleaned_owned
    } else {
        raw
    };

    if cleaned.is_empty() {
        return Ok(Vec::new());
    }
    if cleaned.len() % 4 == 1 {
        return Err(JsError::RangeError(String::from(
            "Invalid Base64 string length",
        )));
    }
    // Check padding placement: '=' may only appear in the last 1 or 2 chars of a multiple-of-4 input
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
    let out_cap = (data.len() / 4) * 3 + ((data.len() % 4) * 3) / 4;
    let mut out = Vec::with_capacity(out_cap);

    let mut chunks = data.chunks_exact(4);
    for chunk in &mut chunks {
        let v0 = B64_DECODE_LUT[chunk[0] as usize];
        let v1 = B64_DECODE_LUT[chunk[1] as usize];
        let v2 = B64_DECODE_LUT[chunk[2] as usize];
        let v3 = B64_DECODE_LUT[chunk[3] as usize];
        if ((v0 | v1 | v2 | v3) & 0x80) != 0 {
            return Err(invalid_b64_chunk_error(chunk));
        }
        out.push((v0 << 2) | (v1 >> 4));
        out.push((v1 << 4) | (v2 >> 2));
        out.push((v2 << 6) | v3);
    }

    let rem = chunks.remainder();
    match rem.len() {
        0 => {}
        2 => {
            let v0 = B64_DECODE_LUT[rem[0] as usize];
            let v1 = B64_DECODE_LUT[rem[1] as usize];
            if ((v0 | v1) & 0x80) != 0 {
                return Err(invalid_b64_chunk_error(rem));
            }
            if (v1 & 0x0F) != 0 {
                return Err(JsError::RangeError(String::from(
                    "Non-zero trailing bits in Base64 input",
                )));
            }
            out.push((v0 << 2) | (v1 >> 4));
        }
        3 => {
            let v0 = B64_DECODE_LUT[rem[0] as usize];
            let v1 = B64_DECODE_LUT[rem[1] as usize];
            let v2 = B64_DECODE_LUT[rem[2] as usize];
            if ((v0 | v1 | v2) & 0x80) != 0 {
                return Err(invalid_b64_chunk_error(rem));
            }
            if (v2 & 0x03) != 0 {
                return Err(JsError::RangeError(String::from(
                    "Non-zero trailing bits in Base64 input",
                )));
            }
            out.push((v0 << 2) | (v1 >> 4));
            out.push((v1 << 4) | (v2 >> 2));
        }
        _ => {
            return Err(JsError::RangeError(String::from(
                "Invalid Base64 string length",
            )));
        }
    }
    Ok(out)
}

/// Web `btoa(data)`: encodes a Latin-1 string (code points `<= 0xFF`) to Base64.
pub fn btoa(input: &str) -> Result<String, JsError> {
    if input.is_ascii() {
        return Ok(base64_encode(input.as_bytes()));
    }
    let mut bytes = Vec::with_capacity(input.len());
    for ch in input.chars() {
        let cp = ch as u32;
        if cp > 0xFF {
            return Err(JsError::RangeError(String::from(
                "The string to be encoded contains characters outside of the Latin1 range",
            )));
        }
        bytes.push(cp as u8);
    }
    Ok(base64_encode(&bytes))
}

/// Web `atob(encodedData)`: decodes Base64 into a Latin-1 string.
pub fn atob(input: &str) -> Result<String, JsError> {
    let bytes = base64_decode(input)?;
    if bytes.is_ascii() {
        if let Ok(s) = String::from_utf8(bytes) {
            return Ok(s);
        }
        return Ok(String::new());
    }
    let mut out = String::with_capacity(bytes.len() + bytes.len() / 4);
    for b in bytes {
        out.push(b as char);
    }
    Ok(out)
}

// ============================================================================
// Web Platform Builtin 4: structuredClone & Cycle-Safe Object Graphs
// ============================================================================

/// Deep-clones a [`JsVal`] per the HTML Structured Clone Algorithm.
/// Supports `Array`, `Object`, `BigInt`, and all JSON primitives; rejects `Symbol`
/// with [`JsError::DataCloneError`].
pub fn structured_clone(val: &JsVal) -> Result<JsVal, JsError> {
    let mut active_ids = Vec::new();
    structured_clone_val(val, &mut active_ids)
}

fn structured_clone_val(val: &JsVal, active_ids: &mut Vec<u64>) -> Result<JsVal, JsError> {
    match val {
        JsVal::Undefined => Ok(JsVal::Undefined),
        JsVal::Null => Ok(JsVal::Null),
        JsVal::Bool(b) => Ok(JsVal::Bool(*b)),
        JsVal::Number(n) => Ok(JsVal::Number(*n)),
        JsVal::BigInt(n) => Ok(JsVal::BigInt(*n)),
        JsVal::Str(s) => Ok(JsVal::Str(s.clone())),
        JsVal::Symbol(_, _) => Err(JsError::DataCloneError(String::from(
            "Symbol could not be cloned",
        ))),
        JsVal::Array(items) => {
            let mut cloned = Vec::with_capacity(items.len());
            for item in items {
                cloned.push(structured_clone_val(item, active_ids)?);
            }
            Ok(JsVal::Array(cloned))
        }
        JsVal::Object(obj) => {
            if obj.id != 0 {
                if active_ids.contains(&obj.id) {
                    return Err(JsError::DataCloneError(String::from(
                        "Use structured_clone_heap for cyclic object graphs",
                    )));
                }
                active_ids.push(obj.id);
            }
            let mut cloned = JsObject::with_id_and_capacity(0, obj.live_len);
            let res = obj.try_for_each_enumerable(|k, d| {
                let v = structured_clone_val(&d.value, active_ids)?;
                let _ = cloned.set(k, v);
                Ok(())
            });
            if obj.id != 0 {
                active_ids.pop();
            }
            res?;
            Ok(JsVal::Object(cloned))
        }
    }
}

/// Handle to a node in a [`JsHeap`] (supports cyclic graphs and shared references).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HeapRef(pub usize);

/// Node value inside a [`JsHeap`].
#[derive(Clone, Debug, PartialEq)]
pub enum HeapVal {
    Undefined,
    Null,
    Bool(bool),
    Number(f64),
    BigInt(i128),
    Str(String),
    Symbol(u64, String),
    Array(Vec<HeapVal>),
    Object(Vec<(String, HeapVal)>),
    Ref(HeapRef),
}

/// Arena-backed object graph enabling true cyclic references for `structured_clone_heap`
/// and `json_stringify_heap`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JsHeap {
    nodes: Vec<HeapVal>,
}

impl JsHeap {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn alloc(&mut self, val: HeapVal) -> HeapRef {
        let id = HeapRef(self.nodes.len());
        self.nodes.push(val);
        id
    }

    pub fn get(&self, r: HeapRef) -> Option<&HeapVal> {
        self.nodes.get(r.0)
    }

    pub fn get_mut(&mut self, r: HeapRef) -> Option<&mut HeapVal> {
        self.nodes.get_mut(r.0)
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

/// Compact open-addressed `HeapRef -> HeapRef` map (`O(reachable)` memory, `O(1)` lookup).
struct HeapRefMap {
    slots: Vec<(usize, usize)>, // (key_plus_one, val); 0 = empty
    len: usize,
}

impl HeapRefMap {
    fn new() -> Self {
        Self {
            slots: vec![(0, 0); 16],
            len: 0,
        }
    }

    #[inline]
    fn hash(k: usize) -> usize {
        (k as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) as usize
    }

    #[inline]
    fn get(&self, r: HeapRef) -> Option<HeapRef> {
        let key = r.0.wrapping_add(1);
        let mask = self.slots.len() - 1;
        let mut idx = Self::hash(r.0) & mask;
        loop {
            let (k, v) = self.slots[idx];
            if k == 0 {
                return None;
            }
            if k == key {
                return Some(HeapRef(v));
            }
            idx = (idx + 1) & mask;
        }
    }

    fn insert(&mut self, r: HeapRef, dst: HeapRef) {
        if self.len.saturating_mul(2) >= self.slots.len() {
            let new_cap = self.slots.len() * 2;
            let mut next = vec![(0usize, 0usize); new_cap];
            let mask = new_cap - 1;
            for &(k, v) in &self.slots {
                if k != 0 {
                    let mut idx = Self::hash(k.wrapping_sub(1)) & mask;
                    while next[idx].0 != 0 {
                        idx = (idx + 1) & mask;
                    }
                    next[idx] = (k, v);
                }
            }
            self.slots = next;
        }
        let key = r.0.wrapping_add(1);
        let mask = self.slots.len() - 1;
        let mut idx = Self::hash(r.0) & mask;
        loop {
            let k = self.slots[idx].0;
            if k == 0 {
                self.slots[idx] = (key, dst.0);
                self.len += 1;
                return;
            }
            if k == key {
                self.slots[idx].1 = dst.0;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Cycle-safe `structuredClone` over a [`JsHeap`].
/// Preserves self-cycles, mutual cycles, and shared diamond references in a fresh [`JsHeap`];
/// rejects any reachable `Symbol` with [`JsError::DataCloneError`].
pub fn structured_clone_heap(
    src: &JsHeap,
    root: HeapRef,
) -> Result<(JsHeap, HeapRef), JsError> {
    let mut dst = JsHeap::new();
    let mut memo = HeapRefMap::new();
    let cloned_root = clone_heap_ref(src, root, &mut dst, &mut memo)?;
    Ok((dst, cloned_root))
}

fn clone_heap_ref(
    src: &JsHeap,
    r: HeapRef,
    dst: &mut JsHeap,
    memo: &mut HeapRefMap,
) -> Result<HeapRef, JsError> {
    if let Some(existing) = memo.get(r) {
        return Ok(existing);
    }
    let node = src
        .get(r)
        .ok_or_else(|| JsError::DataCloneError(String::from("Dangling HeapRef")))?;
    // Pre-allocate slot so cycles resolve to `new_ref`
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
    memo: &mut HeapRefMap,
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
        HeapVal::Ref(target) => {
            let cloned_target = clone_heap_ref(src, *target, dst, memo)?;
            Ok(HeapVal::Ref(cloned_target))
        }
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

/// `JSON.stringify` over a [`JsHeap`] with true cycle detection (`TypeError`) while permitting
/// shared non-cyclic DAG nodes.
pub fn json_stringify_heap(
    heap: &JsHeap,
    root: HeapRef,
    space: Option<&str>,
) -> Result<Option<String>, JsError> {
    let gap: String = space
        .map(|s| s.chars().take(10).collect())
        .unwrap_or_default();
    let mut active = BTreeSet::new();
    let mut out = String::with_capacity(64);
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
                push_js_number(*n, out);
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
                if !stringify_heap_val(heap, item, gap, depth + 1, active, out)? {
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
            let mut wrote_any = false;
            for (k, v) in entries {
                if depth < MAX_JSON_DEPTH
                    && matches!(v, HeapVal::Undefined | HeapVal::Symbol(_, _))
                {
                    continue;
                }
                let before_entry = out.len();
                if !wrote_any {
                    out.push('{');
                } else {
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
                if stringify_heap_val(heap, v, gap, depth + 1, active, out)? {
                    wrote_any = true;
                } else {
                    out.truncate(before_entry);
                }
            }
            if !wrote_any {
                out.push_str("{}");
                return Ok(true);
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

// ============================================================================
// Web Platform Builtin 5: JsDate (Howard Hinnant Civil Calendar Math)
// ============================================================================

/// Maximum valid ECMAScript Date magnitude in milliseconds (`±8.64e15`).
pub const MAX_DATE_MS: f64 = 8_640_000_000_000_000.0;
const MS_PER_DAY: i64 = 86_400_000;
const MS_PER_HOUR: i64 = 3_600_000;
const MS_PER_MINUTE: i64 = 60_000;
const MS_PER_SECOND: i64 = 1_000;

/// Decomposed UTC date/time components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UtcDateParts {
    pub year: i64,
    /// 1..=12
    pub month: u32,
    /// 1..=31
    pub day: u32,
    /// 0..=23
    pub hour: u32,
    /// 0..=59
    pub minute: u32,
    /// 0..=59
    pub second: u32,
    /// 0..=999
    pub millisecond: u32,
    /// 0 = Sunday ..= 6 = Saturday
    pub weekday: u32,
}

/// Howard Hinnant's `days_from_civil`: converts proleptic Gregorian `(year, month 1..=12, day 1..=31)`
/// to days since 1970-01-01.
pub fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64; // [0, 399]
    let m = month as u64;
    let d = day as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + (doe as i64) - 719_468
}

/// Howard Hinnant's `civil_from_days`: converts days since 1970-01-01 to
/// proleptic Gregorian `(year, month 1..=12, day 1..=31)`.
pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as u32, d as u32)
}

/// Returns `true` if `year` is a proleptic Gregorian leap year.
pub fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0)
}

/// Number of days in `month` (1..=12) of `year`.
pub fn days_in_month(year: i64, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Pure `#![no_std]` ECMAScript `Date` implementation.
#[derive(Clone, Copy, Debug)]
pub struct JsDate {
    epoch_ms: f64,
}

impl JsDate {
    /// Construct from epoch milliseconds (TimeClip per ES2022 §21.4.1.15).
    pub fn from_epoch_ms(ms: f64) -> Self {
        if !ms.is_finite() || f64_abs(ms) > MAX_DATE_MS {
            Self { epoch_ms: f64::NAN }
        } else {
            let clipped = f64_trunc(ms);
            Self {
                epoch_ms: if clipped == 0.0 { 0.0 } else { clipped },
            }
        }
    }

    /// Construct an invalid Date (`NaN`).
    pub const fn invalid() -> Self {
        Self { epoch_ms: f64::NAN }
    }

    /// Construct from UTC calendar components (`month` 1..=12, `day` 1..=31).
    pub fn from_utc_parts(
        year: i64,
        month: u32,
        day: u32,
        hour: u32,
        minute: u32,
        second: u32,
        millisecond: u32,
    ) -> Self {
        // Outside these ranges `days_from_civil` would underflow or overflow; the
        // year bound is far beyond the +-275,760-year ECMAScript time range.
        if !(1..=12).contains(&month) || !(1..=31).contains(&day) || !(-1_000_000..=1_000_000).contains(&year) {
            return Self::invalid();
        }
        let days = days_from_civil(year, month, day);
        let total_ms = days
            .saturating_mul(MS_PER_DAY)
            .saturating_add((hour as i64) * MS_PER_HOUR)
            .saturating_add((minute as i64) * MS_PER_MINUTE)
            .saturating_add((second as i64) * MS_PER_SECOND)
            .saturating_add(millisecond as i64);
        Self::from_epoch_ms(total_ms as f64)
    }

    pub fn is_valid(&self) -> bool {
        self.epoch_ms.is_finite()
    }

    pub fn get_time(&self) -> f64 {
        self.epoch_ms
    }

    /// Decompose into UTC calendar components.
    pub fn utc_parts(&self) -> Option<UtcDateParts> {
        if !self.is_valid() {
            return None;
        }
        let ms_total = f64_floor(self.epoch_ms) as i64;
        let days = ms_total.div_euclid(MS_PER_DAY);
        let day_ms = ms_total.rem_euclid(MS_PER_DAY);
        let (year, month, day) = civil_from_days(days);
        let hour = (day_ms / MS_PER_HOUR) as u32;
        let minute = ((day_ms % MS_PER_HOUR) / MS_PER_MINUTE) as u32;
        let second = ((day_ms % MS_PER_MINUTE) / MS_PER_SECOND) as u32;
        let millisecond = (day_ms % MS_PER_SECOND) as u32;
        // 1970-01-01 was Thursday (4)
        let weekday = (days + 4).rem_euclid(7) as u32;
        Some(UtcDateParts {
            year,
            month,
            day,
            hour,
            minute,
            second,
            millisecond,
            weekday,
        })
    }

    /// `Date.prototype.toISOString()`.
    pub fn to_iso_string(&self) -> Result<String, JsError> {
        let p = self
            .utc_parts()
            .ok_or_else(|| JsError::RangeError(String::from("Invalid time value")))?;
        let mut buf = [0u8; 27];
        let pos = if (0..=9999).contains(&p.year) {
            let y = p.year as usize;
            let hi = (y / 100) * 2;
            let lo = (y % 100) * 2;
            buf[0] = DEC_PAIR_LUT[hi];
            buf[1] = DEC_PAIR_LUT[hi + 1];
            buf[2] = DEC_PAIR_LUT[lo];
            buf[3] = DEC_PAIR_LUT[lo + 1];
            4
        } else {
            buf[0] = if p.year < 0 { b'-' } else { b'+' };
            let y = p.year.unsigned_abs() as usize;
            let p0 = ((y / 10_000) % 100) * 2;
            let p1 = ((y / 100) % 100) * 2;
            let p2 = (y % 100) * 2;
            buf[1] = DEC_PAIR_LUT[p0];
            buf[2] = DEC_PAIR_LUT[p0 + 1];
            buf[3] = DEC_PAIR_LUT[p1];
            buf[4] = DEC_PAIR_LUT[p1 + 1];
            buf[5] = DEC_PAIR_LUT[p2];
            buf[6] = DEC_PAIR_LUT[p2 + 1];
            7
        };
        let m = (p.month as usize) * 2;
        let d = (p.day as usize) * 2;
        let hh = (p.hour as usize) * 2;
        let mm = (p.minute as usize) * 2;
        let ss = (p.second as usize) * 2;
        let ms = p.millisecond as usize;
        let ms_lo = (ms % 100) * 2;

        buf[pos] = b'-';
        buf[pos + 1] = DEC_PAIR_LUT[m];
        buf[pos + 2] = DEC_PAIR_LUT[m + 1];
        buf[pos + 3] = b'-';
        buf[pos + 4] = DEC_PAIR_LUT[d];
        buf[pos + 5] = DEC_PAIR_LUT[d + 1];
        buf[pos + 6] = b'T';
        buf[pos + 7] = DEC_PAIR_LUT[hh];
        buf[pos + 8] = DEC_PAIR_LUT[hh + 1];
        buf[pos + 9] = b':';
        buf[pos + 10] = DEC_PAIR_LUT[mm];
        buf[pos + 11] = DEC_PAIR_LUT[mm + 1];
        buf[pos + 12] = b':';
        buf[pos + 13] = DEC_PAIR_LUT[ss];
        buf[pos + 14] = DEC_PAIR_LUT[ss + 1];
        buf[pos + 15] = b'.';
        buf[pos + 16] = b'0' + (ms / 100) as u8;
        buf[pos + 17] = DEC_PAIR_LUT[ms_lo];
        buf[pos + 18] = DEC_PAIR_LUT[ms_lo + 1];
        buf[pos + 19] = b'Z';
        let total = pos + 20;
        Ok(String::from(core::str::from_utf8(&buf[..total]).unwrap_or("")))
    }

    /// `Date.parse(str)` supporting ISO-8601 date-time formats with optional `Z` or `±HH:MM` offset.
    pub fn parse(input: &str) -> Self {
        parse_iso8601_date(input.trim()).unwrap_or_else(JsDate::invalid)
    }
}

fn parse_iso8601_date(s: &str) -> Option<JsDate> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut pos = 0usize;

    // Year: YYYY or ±YYYYYY
    let year: i64 = if bytes[0] == b'+' || bytes[0] == b'-' {
        let neg = bytes[0] == b'-';
        pos += 1;
        let y = parse_fixed_digits(bytes, &mut pos, 6)? as i64;
        if neg {
            if y == 0 {
                return None; // -000000 is invalid per ES spec
            }
            -y
        } else {
            y
        }
    } else {
        parse_fixed_digits(bytes, &mut pos, 4)? as i64
    };

    let mut month = 1u32;
    let mut day = 1u32;
    if pos < bytes.len() && bytes[pos] == b'-' {
        pos += 1;
        month = parse_fixed_digits(bytes, &mut pos, 2)?;
        if !(1..=12).contains(&month) {
            return None;
        }
        if pos < bytes.len() && bytes[pos] == b'-' {
            pos += 1;
            day = parse_fixed_digits(bytes, &mut pos, 2)?;
            let max_day = days_in_month(year, month);
            if day < 1 || day > max_day {
                return None;
            }
        }
    }

    let mut hour = 0u32;
    let mut minute = 0u32;
    let mut second = 0u32;
    let mut ms = 0u32;
    let mut tz_offset_ms: i64 = 0;

    if pos < bytes.len() {
        if bytes[pos] != b'T' && bytes[pos] != b't' && bytes[pos] != b' ' {
            return None;
        }
        pos += 1;
        hour = parse_fixed_digits(bytes, &mut pos, 2)?;
        if pos >= bytes.len() || bytes[pos] != b':' {
            return None;
        }
        pos += 1;
        minute = parse_fixed_digits(bytes, &mut pos, 2)?;
        if hour > 24 || minute > 59 || (hour == 24 && minute > 0) {
            return None;
        }
        if pos < bytes.len() && bytes[pos] == b':' {
            pos += 1;
            second = parse_fixed_digits(bytes, &mut pos, 2)?;
            if second > 59 || (hour == 24 && second > 0) {
                return None;
            }
            if pos < bytes.len() && bytes[pos] == b'.' {
                pos += 1;
                let frac_start = pos;
                while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                let frac_len = pos - frac_start;
                if frac_len == 0 {
                    return None;
                }
                let d0 = (bytes[frac_start] - b'0') as u32;
                let d1 = if frac_len >= 2 {
                    (bytes[frac_start + 1] - b'0') as u32
                } else {
                    0
                };
                let d2 = if frac_len >= 3 {
                    (bytes[frac_start + 2] - b'0') as u32
                } else {
                    0
                };
                ms = d0 * 100 + d1 * 10 + d2;
                if hour == 24 && ms > 0 {
                    return None;
                }
            }
        }

        // Optional timezone: Z or ±HH:MM
        if pos < bytes.len() {
            match bytes[pos] {
                b'Z' | b'z' => {
                    pos += 1;
                }
                b'+' | b'-' => {
                    let sign: i64 = if bytes[pos] == b'+' { 1 } else { -1 };
                    pos += 1;
                    let tz_h = parse_fixed_digits(bytes, &mut pos, 2)? as i64;
                    if pos < bytes.len() && bytes[pos] == b':' {
                        pos += 1;
                    }
                    let tz_m = parse_fixed_digits(bytes, &mut pos, 2)? as i64;
                    if tz_h > 23 || tz_m > 59 {
                        return None;
                    }
                    tz_offset_ms = sign * (tz_h * MS_PER_HOUR + tz_m * MS_PER_MINUTE);
                }
                _ => return None,
            }
        }
    }

    if pos != bytes.len() {
        return None;
    }

    let base = JsDate::from_utc_parts(year, month, day, hour, minute, second, ms);
    if !base.is_valid() {
        return None;
    }
    Some(JsDate::from_epoch_ms(base.get_time() - (tz_offset_ms as f64)))
}

fn parse_fixed_digits(bytes: &[u8], pos: &mut usize, count: usize) -> Option<u32> {
    if *pos + count > bytes.len() {
        return None;
    }
    let mut acc = 0u32;
    for i in 0..count {
        let b = bytes[*pos + i];
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc * 10 + (b - b'0') as u32;
    }
    *pos += count;
    Some(acc)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_object_descriptors_and_freeze_seal_invariants() {
        let mut obj = JsObject::new();
        define_property(&mut obj, "a", PropertyDescriptor::data(JsVal::Number(1.0))).unwrap();
        define_property(
            &mut obj,
            "hidden",
            PropertyDescriptor {
                value: JsVal::Str(String::from("secret")),
                writable: true,
                enumerable: false,
                configurable: true,
            },
        )
        .unwrap();

        let desc = get_own_property_descriptor(&obj, "hidden").unwrap();
        assert!(!desc.enumerable);
        assert_eq!(desc.value, JsVal::Str(String::from("secret")));

        // Seal: allows modifying writable property value, forbids adding/deleting/reconfiguring
        object_seal(&mut obj);
        assert!(object_is_sealed(&obj));
        assert!(!object_is_frozen(&obj));
        assert!(obj.set("a", JsVal::Number(2.0)).is_ok());
        assert!(obj.set("new_prop", JsVal::Bool(true)).is_err());
        assert!(obj.delete("a").is_err());

        // Freeze: forbids all value mutations too
        object_freeze(&mut obj);
        assert!(object_is_frozen(&obj));
        assert!(object_is_sealed(&obj));
        assert!(obj.set("a", JsVal::Number(3.0)).is_err());
        assert!(define_property(
            &mut obj,
            "a",
            PropertyDescriptor {
                value: JsVal::Number(99.0),
                writable: false,
                enumerable: true,
                configurable: false,
            },
        )
        .is_err());
        // No-op redefinition with SameValue succeeds per ES spec
        assert!(define_property(
            &mut obj,
            "a",
            PropertyDescriptor {
                value: JsVal::Number(2.0),
                writable: false,
                enumerable: true,
                configurable: false,
            },
        )
        .is_ok());
    }

    #[test]
    fn test_object_assign_keys_values_entries_from_entries() {
        let mut src = JsObject::new();
        src.set("b", JsVal::Number(2.0)).unwrap();
        src.set("10", JsVal::Str(String::from("ten"))).unwrap();
        src.set("2", JsVal::Str(String::from("two"))).unwrap();
        src.set("a", JsVal::Number(1.0)).unwrap();
        define_property(
            &mut src,
            "non_enum",
            PropertyDescriptor::default_defined(JsVal::Bool(true)),
        )
        .unwrap();

        // Array indices come first in numeric order, then string keys in insertion order
        assert_eq!(object_keys(&src), vec!["2", "10", "b", "a"]);
        assert_eq!(
            object_values(&src),
            vec![
                JsVal::Str(String::from("two")),
                JsVal::Str(String::from("ten")),
                JsVal::Number(2.0),
                JsVal::Number(1.0),
            ]
        );

        let entries = object_entries(&src);
        let rebuilt = object_from_entries(&entries);
        assert_eq!(object_keys(&rebuilt), vec!["2", "10", "b", "a"]);
        assert!(!rebuilt.has_own("non_enum"));

        let mut target = JsObject::new();
        target.set("b", JsVal::Number(0.0)).unwrap();
        object_assign(&mut target, &[&src]).unwrap();
        assert_eq!(target.get("b"), Some(&JsVal::Number(2.0)));
        assert!(!target.has_own("non_enum"));

        // Assign into frozen target must fail with TypeError
        object_freeze(&mut target);
        assert!(matches!(
            object_assign(&mut target, &[&src]),
            Err(JsError::TypeError(_))
        ));
    }

    #[test]
    fn test_array_hof_map_filter_reduce_flat_find_some_every() {
        let nums: Vec<JsVal> = (1..=5).map(|n| JsVal::Number(n as f64)).collect();

        let doubled = array_map(&nums, |v, _| JsVal::Number(v.to_number() * 2.0));
        assert_eq!(doubled[4], JsVal::Number(10.0));

        let evens = array_filter(&nums, |v, _| (v.to_number() as i64) % 2 == 0);
        assert_eq!(evens, vec![JsVal::Number(2.0), JsVal::Number(4.0)]);

        let sum = array_reduce(&nums, Some(JsVal::Number(0.0)), |acc, v, _| {
            JsVal::Number(acc.to_number() + v.to_number())
        })
        .unwrap();
        assert_eq!(sum, JsVal::Number(15.0));

        // Empty reduce without initial value throws TypeError
        assert!(matches!(
            array_reduce(&[], None, |a, _, _| a),
            Err(JsError::TypeError(_))
        ));

        let concat_right = array_reduce_right(
            &[
                JsVal::Str(String::from("a")),
                JsVal::Str(String::from("b")),
                JsVal::Str(String::from("c")),
            ],
            None,
            |acc, v, _| JsVal::Str(format!("{}{}", acc.to_js_string(), v.to_js_string())),
        )
        .unwrap();
        assert_eq!(concat_right, JsVal::Str(String::from("cba")));

        let nested = vec![
            JsVal::Number(1.0),
            JsVal::Array(vec![
                JsVal::Number(2.0),
                JsVal::Array(vec![JsVal::Number(3.0)]),
            ]),
        ];
        assert_eq!(
            array_flat(&nested, 2),
            vec![JsVal::Number(1.0), JsVal::Number(2.0), JsVal::Number(3.0)]
        );
        let flat_mapped = array_flat_map(&nums[..2], |v, _| {
            JsVal::Array(vec![v.clone(), JsVal::Number(v.to_number() * 10.0)])
        });
        assert_eq!(
            flat_mapped,
            vec![
                JsVal::Number(1.0),
                JsVal::Number(10.0),
                JsVal::Number(2.0),
                JsVal::Number(20.0),
            ]
        );

        assert_eq!(
            array_find(&nums, |v, _| v.to_number() > 3.0),
            Some(JsVal::Number(4.0))
        );
        assert_eq!(array_find_index(&nums, |v, _| v.to_number() == 99.0), -1);
        assert!(array_some(&nums, |v, _| v.to_number() == 5.0));
        assert!(array_every(&nums, |v, _| v.to_number() > 0.0));
    }

    #[test]
    fn test_array_includes_same_value_zero_slice_splice() {
        let arr = vec![
            JsVal::Number(1.0),
            JsVal::Number(f64::NAN),
            JsVal::Number(-0.0),
            JsVal::Str(String::from("kaleidoscope")),
        ];
        assert!(array_includes(&arr, &JsVal::Number(f64::NAN), 0));
        assert!(array_includes(&arr, &JsVal::Number(0.0), 0));
        assert!(!array_includes(&arr, &JsVal::Number(f64::NAN), 2));
        assert!(array_includes(&arr, &JsVal::Str(String::from("kaleidoscope")), -1));

        let sliced = array_slice(&arr, Some(-2), None);
        assert_eq!(sliced.len(), 2);
        assert_eq!(sliced[1], JsVal::Str(String::from("kaleidoscope")));

        let mut mutable = vec![
            JsVal::Number(10.0),
            JsVal::Number(20.0),
            JsVal::Number(30.0),
            JsVal::Number(40.0),
        ];
        let removed = array_splice(
            &mut mutable,
            1,
            Some(2),
            vec![JsVal::Number(25.0)],
        );
        assert_eq!(removed, vec![JsVal::Number(20.0), JsVal::Number(30.0)]);
        assert_eq!(
            mutable,
            vec![JsVal::Number(10.0), JsVal::Number(25.0), JsVal::Number(40.0)]
        );
    }

    #[test]
    fn test_array_timsort_stability_and_default_sort() {
        // Build 120 tagged objects with 6 distinct keys to exercise TimSort multi-run merging
        let mut items: Vec<JsVal> = Vec::with_capacity(120);
        for i in 0..120usize {
            let key = ((i * 7 + 3) % 6) as f64;
            let mut obj = JsObject::new();
            obj.set("k", JsVal::Number(key)).unwrap();
            obj.set("seq", JsVal::Number(i as f64)).unwrap();
            items.push(JsVal::Object(obj));
        }

        array_sort(&mut items, |a, b| {
            let ka = match a {
                JsVal::Object(o) => o.get("k").unwrap().to_number(),
                _ => 0.0,
            };
            let kb = match b {
                JsVal::Object(o) => o.get("k").unwrap().to_number(),
                _ => 0.0,
            };
            ka.total_cmp(&kb)
        });

        // Verify sorted order AND strict stability (equal keys preserve original `seq` order)
        for pair in items.windows(2) {
            let (JsVal::Object(a), JsVal::Object(b)) = (&pair[0], &pair[1]) else {
                panic!("expected objects");
            };
            let ka = a.get("k").unwrap().to_number();
            let kb = b.get("k").unwrap().to_number();
            assert!(ka <= kb);
            if ka == kb {
                let sa = a.get("seq").unwrap().to_number();
                let sb = b.get("seq").unwrap().to_number();
                assert!(sa < sb, "TimSort violated stability: {} >= {}", sa, sb);
            }
        }

        // Default JS sort puts Undefined at the end and sorts numbers lexicographically
        let mut mixed = vec![
            JsVal::Number(10.0),
            JsVal::Undefined,
            JsVal::Number(2.0),
            JsVal::Number(1.0),
        ];
        array_sort_default(&mut mixed);
        assert_eq!(
            mixed,
            vec![
                JsVal::Number(1.0),
                JsVal::Number(10.0),
                JsVal::Number(2.0),
                JsVal::Undefined,
            ]
        );
    }

    #[test]
    fn test_string_unicode_utf16_slice_substring_at() {
        // "A😀B" has UTF-16 code units: 'A'(0), 0xD83D(1), 0xDE00(2), 'B'(3) => len 4
        let s = "A😀B";
        assert_eq!(str_utf16_len(s), 4);
        assert_eq!(str_char_code_at(s, 0), Some(b'A' as u16));
        assert_eq!(str_char_code_at(s, 1), Some(0xD83D));
        assert_eq!(str_char_code_at(s, 2), Some(0xDE00));
        assert_eq!(str_code_point_at(s, 1), Some(0x1F600));

        assert_eq!(str_slice(s, 1, Some(3)), "😀");
        assert_eq!(str_slice(s, -1, None), "B");
        assert_eq!(str_substring(s, 3, Some(1)), "😀");
        assert_eq!(str_substring(s, -5, Some(1)), "A");
        assert_eq!(str_at(s, -1), Some(String::from("B")));
        assert_eq!(str_at(s, 10), None);
    }

    #[test]
    fn test_string_split_trim_pad_replace_all_search() {
        let ws = "\u{FEFF}\u{00A0}  hello\u{2028} ";
        assert_eq!(str_trim(ws), "hello");
        assert_eq!(str_trim_start(ws), "hello\u{2028} ");
        assert_eq!(str_trim_end(ws), "\u{FEFF}\u{00A0}  hello");

        assert_eq!(str_pad_start("5", 4, "0"), "0005");
        assert_eq!(str_pad_end("hi", 5, "._"), "hi._.");
        assert_eq!(str_replace_all("a-b-c", "-", "::"), "a::b::c");
        assert_eq!(str_replace_all("ab", "", "|"), "|a|b|");

        assert_eq!(str_split("a,b,c,d", Some(","), Some(2)), vec!["a", "b"]);
        assert_eq!(str_split("abc", Some(""), None), vec!["a", "b", "c"]);
        assert!(str_starts_with("hello world", "world", 6));
        assert!(str_ends_with("hello world", "hello", Some(5)));
        assert!(str_includes("hello world", "lo wo", 3));
        assert!(!str_includes("hello world", "hello", 1));
    }

    #[test]
    fn test_json_parse_surrogate_pairs_depth_limit_and_reviver() {
        let parsed = json_parse(r#"{"emoji":"\uD83D\uDE00","nums":[1,2.5,-3e2],"ok":true}"#)
            .unwrap();
        let JsVal::Object(obj) = parsed else {
            panic!("expected object");
        };
        assert_eq!(obj.get("emoji"), Some(&JsVal::Str(String::from("😀"))));
        assert_eq!(
            obj.get("nums"),
            Some(&JsVal::Array(vec![
                JsVal::Number(1.0),
                JsVal::Number(2.5),
                JsVal::Number(-300.0),
            ]))
        );

        // Reviver doubles numbers and drops key "drop"
        let revived = json_parse_with_reviver(r#"{"a":3,"drop":99}"#, |k, v| {
            if k == "drop" {
                JsVal::Undefined
            } else if let JsVal::Number(n) = v {
                JsVal::Number(n * 2.0)
            } else {
                v
            }
        })
        .unwrap();
        let JsVal::Object(robj) = revived else {
            panic!("expected object");
        };
        assert_eq!(robj.get("a"), Some(&JsVal::Number(6.0)));
        assert!(!robj.has_own("drop"));

        // Depth limit exceeded (129 nested arrays)
        let deep = format!("{}{}", "[".repeat(MAX_JSON_DEPTH + 1), "]".repeat(MAX_JSON_DEPTH + 1));
        assert!(matches!(json_parse(&deep), Err(JsError::RangeError(_))));

        // Invalid leading zero rejected per RFC 8259
        assert!(matches!(json_parse("01"), Err(JsError::SyntaxError(_))));
    }

    #[test]
    fn test_json_stringify_cycle_replacer_and_space() {
        // 1. Cycle detection via JsObject::id
        let mut inner = JsObject::with_id(42);
        inner.set("x", JsVal::Number(1.0)).unwrap();
        let mut outer = JsObject::with_id(42);
        outer.set("self", JsVal::Object(inner)).unwrap();
        assert!(matches!(
            json_stringify(&JsVal::Object(outer), None),
            Err(JsError::TypeError(_))
        ));

        // 2. True cyclic graph via JsHeap -> TypeError; shared DAG -> allowed
        let mut heap = JsHeap::new();
        let shared = heap.alloc(HeapVal::Object(vec![(
            String::from("v"),
            HeapVal::Number(7.0),
        )]));
        let dag = heap.alloc(HeapVal::Array(vec![
            HeapVal::Ref(shared),
            HeapVal::Ref(shared),
        ]));
        assert_eq!(
            json_stringify_heap(&heap, dag, None).unwrap(),
            Some(String::from("[{\"v\":7},{\"v\":7}]"))
        );

        let cyc = heap.alloc(HeapVal::Object(Vec::new()));
        if let Some(HeapVal::Object(entries)) = heap.get_mut(cyc) {
            entries.push((String::from("loop"), HeapVal::Ref(cyc)));
        }
        assert!(matches!(
            json_stringify_heap(&heap, cyc, None),
            Err(JsError::TypeError(_))
        ));

        // 3. BigInt throws TypeError; NaN/Infinity become null; replacer + space works
        assert!(matches!(
            json_stringify(&JsVal::BigInt(123), None),
            Err(JsError::TypeError(_))
        ));
        let mut obj = JsObject::new();
        obj.set("n", JsVal::Number(f64::NAN)).unwrap();
        obj.set("keep", JsVal::Number(5.0)).unwrap();
        obj.set("secret", JsVal::Str(String::from("hide"))).unwrap();
        let pretty = json_stringify_with_replacer(
            &JsVal::Object(obj),
            Some(|k: &str, v: &JsVal| {
                if k == "secret" {
                    JsVal::Undefined
                } else {
                    v.clone()
                }
            }),
            Some("  "),
        )
        .unwrap()
        .unwrap();
        assert_eq!(pretty, "{\n  \"n\": null,\n  \"keep\": 5\n}");
    }

    #[test]
    fn test_url_parsing_resolution_and_search_params() {
        let base = Url::parse("https://Example.COM:443/a/b/c.html?x=1&y=hello+world#top").unwrap();
        assert_eq!(base.scheme, "https");
        assert_eq!(base.host, "example.com");
        assert_eq!(base.port, None); // default 443 stripped
        assert_eq!(base.origin(), "https://example.com");
        assert_eq!(base.href(), "https://example.com/a/b/c.html?x=1&y=hello+world#top");

        let resolved = Url::parse_with_base("../d/./e.js?q=rust%20os#sec", &base).unwrap();
        assert_eq!(resolved.href(), "https://example.com/a/d/e.js?q=rust%20os#sec");

        let mut sp = base.search_params();
        assert_eq!(sp.get("y"), Some("hello world"));
        sp.append("a", "first");
        sp.set("x", "42");
        sp.sort();
        assert_eq!(sp.to_query_string(), "a=first&x=42&y=hello+world");
    }

    #[test]
    fn test_text_encoder_decoder_utf8_and_fatal_mode() {
        let enc = TextEncoder::new();
        let bytes = enc.encode("Hello 🌐");
        let dec = TextDecoder::new(false, false);
        assert_eq!(dec.decode(&bytes).unwrap(), "Hello 🌐");

        // encode_into respects buffer boundary without splitting multibyte char
        let mut dst = [0u8; 7];
        let (read_u16, written) = enc.encode_into("Hello 🌐", &mut dst);
        assert_eq!(read_u16, 6); // "Hello "
        assert_eq!(written, 6);

        // BOM stripping vs ignore_bom
        let with_bom = [0xEF, 0xBB, 0xBF, b'o', b'k'];
        assert_eq!(dec.decode(&with_bom).unwrap(), "ok");
        let keep_bom = TextDecoder::new(false, true);
        assert_eq!(keep_bom.decode(&with_bom).unwrap(), "\u{FEFF}ok");

        // Invalid UTF-8: replacement in non-fatal, TypeError in fatal
        let invalid = [b'a', 0xFF, 0xC0, 0xAF, b'b'];
        assert_eq!(dec.decode(&invalid).unwrap(), "a\u{FFFD}\u{FFFD}\u{FFFD}b");
        let fatal_dec = TextDecoder::new(true, false);
        assert!(matches!(
            fatal_dec.decode(&invalid),
            Err(JsError::TypeError(_))
        ));
    }

    #[test]
    fn test_base64_btoa_atob_strict_validation() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(btoa("Kaleidoscope!").unwrap(), "S2FsZWlkb3Njb3BlIQ==");
        assert_eq!(atob("S2FsZWlk\n b3Njb3BlIQ==").unwrap(), "Kaleidoscope!");

        // Reject > 0xFF in btoa
        assert!(btoa("emoji 😀").is_err());
        // Reject bad length, bad char, misplaced padding
        assert!(base64_decode("A").is_err());
        assert!(base64_decode("Zm9$").is_err());
        assert!(base64_decode("Z=9v").is_err());
    }

    #[test]
    fn test_structured_clone_cycles_bigint_and_symbol_rejection() {
        // Value clone preserves BigInt and rejects Symbol
        let mut obj = JsObject::new();
        obj.set("big", JsVal::BigInt(170_141_183_460_469_231_731_687_303_715_884_105_727))
            .unwrap();
        let cloned = structured_clone(&JsVal::Object(obj.clone())).unwrap();
        assert_eq!(cloned, JsVal::Object(obj));

        let with_sym = JsVal::Array(vec![JsVal::Symbol(1, String::from("s"))]);
        assert!(matches!(
            structured_clone(&with_sym),
            Err(JsError::DataCloneError(_))
        ));

        // Cycle-safe graph clone preserves self-cycle & mutual cycle in fresh heap
        let mut heap = JsHeap::new();
        let a = heap.alloc(HeapVal::Object(Vec::new()));
        let b = heap.alloc(HeapVal::Object(vec![
            (String::from("back"), HeapVal::Ref(a)),
            (String::from("big"), HeapVal::BigInt(-999_999_999_999)),
        ]));
        if let Some(HeapVal::Object(entries)) = heap.get_mut(a) {
            entries.push((String::from("self"), HeapVal::Ref(a)));
            entries.push((String::from("peer"), HeapVal::Ref(b)));
        }

        let (cloned_heap, cloned_a) = structured_clone_heap(&heap, a).unwrap();
        assert_eq!(cloned_heap.len(), 2);
        let HeapVal::Object(a_entries) = cloned_heap.get(cloned_a).unwrap() else {
            panic!("expected cloned object");
        };
        assert_eq!(a_entries[0], (String::from("self"), HeapVal::Ref(cloned_a)));
        let HeapVal::Ref(cloned_b) = a_entries[1].1 else {
            panic!("expected peer ref");
        };
        let HeapVal::Object(b_entries) = cloned_heap.get(cloned_b).unwrap() else {
            panic!("expected peer object");
        };
        assert_eq!(b_entries[0], (String::from("back"), HeapVal::Ref(cloned_a)));
        assert_eq!(
            b_entries[1],
            (String::from("big"), HeapVal::BigInt(-999_999_999_999))
        );

        // Heap containing Symbol is rejected with DataCloneError
        let mut bad_heap = JsHeap::new();
        let sym_root = bad_heap.alloc(HeapVal::Array(vec![HeapVal::Symbol(
            9,
            String::from("nope"),
        )]));
        assert!(matches!(
            structured_clone_heap(&bad_heap, sym_root),
            Err(JsError::DataCloneError(_))
        ));
    }

    #[test]
    fn test_js_date_iso8601_leap_years_and_timezones() {
        // Unix epoch
        let epoch = JsDate::from_epoch_ms(0.0);
        assert_eq!(epoch.to_iso_string().unwrap(), "1970-01-01T00:00:00.000Z");
        assert_eq!(epoch.utc_parts().unwrap().weekday, 4); // Thursday

        // Leap years: 2000 & 2024 valid; 1900 & 2023 invalid Feb 29
        let leap_2000 = JsDate::parse("2000-02-29T12:34:56.789Z");
        assert!(leap_2000.is_valid());
        assert_eq!(leap_2000.to_iso_string().unwrap(), "2000-02-29T12:34:56.789Z");

        let leap_2024 = JsDate::parse("2024-02-29T00:00:00Z");
        assert!(leap_2024.is_valid());
        assert_eq!(leap_2024.to_iso_string().unwrap(), "2024-02-29T00:00:00.000Z");

        assert!(!JsDate::parse("1900-02-29T00:00:00Z").is_valid());
        assert!(!JsDate::parse("2023-02-29T00:00:00Z").is_valid());

        // Timezone offset normalization (+02:00 -> subtract 2h for UTC)
        let tz = JsDate::parse("2026-12-03T14:30:00+02:00");
        assert_eq!(tz.to_iso_string().unwrap(), "2026-12-03T12:30:00.000Z");

        // Pre-1970 negative epoch timestamp
        let moon = JsDate::parse("1969-07-20T20:17:40.000Z");
        assert!(moon.get_time() < 0.0);
        assert_eq!(moon.to_iso_string().unwrap(), "1969-07-20T20:17:40.000Z");

        // Invalid date toISOString throws RangeError
        assert!(matches!(
            JsDate::invalid().to_iso_string(),
            Err(JsError::RangeError(_))
        ));
    }

    #[test]
    fn from_utc_parts_out_of_range_is_invalid_not_a_panic() {
        // Found by fuzz_es2024_stdlib_crypto: day 0 underflowed in days_from_civil.
        assert!(!JsDate::from_utc_parts(2020, 1, 0, 0, 0, 0, 0).is_valid());
        assert!(!JsDate::from_utc_parts(2020, 0, 1, 0, 0, 0, 0).is_valid());
        assert!(!JsDate::from_utc_parts(2020, 13, 1, 0, 0, 0, 0).is_valid());
        assert!(!JsDate::from_utc_parts(i64::MAX, 1, 1, 0, 0, 0, 0).is_valid());
        assert!(JsDate::from_utc_parts(2020, 2, 29, 0, 0, 0, 0).is_valid());
    }

    #[test]
    fn test_json_parse_string_utf8_escapes_surrogates_and_control_rejection() {
        // Empty string & pure unescaped ASCII/UTF-8 across 8-byte SWAR chunk boundaries
        assert_eq!(json_parse(r#""""#).unwrap(), JsVal::Str(String::new()));
        let utf8_unsec = "aé東京😀_0123456789_café_résumé_🚀_\u{007F}_end";
        let raw = format!("\"{}\"", utf8_unsec);
        assert_eq!(json_parse(&raw).unwrap(), JsVal::Str(String::from(utf8_unsec)));

        // Mixed escapes + multi-byte UTF-8 + surrogate pairs + lone surrogates
        let mixed = r#""pre_東京_\n\r\t\b\f\"\\\/_\u0041_\uD83D\uDE80_\uD83D\u0042_\uDC00_😀_post""#;
        assert_eq!(
            json_parse(mixed).unwrap(),
            JsVal::Str(String::from(
                "pre_東京_\n\r\t\u{0008}\u{000C}\"\\/_A_🚀_\u{FFFD}B_\u{FFFD}_😀_post"
            ))
        );

        // Unescaped control characters 0x00..=0x1F at every offset within an 8-byte word
        for ctrl in 0x00u8..=0x1Fu8 {
            for prefix_len in 0..=9usize {
                let mut payload = String::from("\"");
                for _ in 0..prefix_len {
                    payload.push('x');
                }
                payload.push(ctrl as char);
                payload.push_str("tail\"");
                let err = json_parse(&payload).unwrap_err();
                assert!(
                    matches!(err, JsError::SyntaxError(ref m) if m.contains("Unescaped control character")),
                    "ctrl=0x{:02X} prefix_len={}: got {:?}",
                    ctrl,
                    prefix_len,
                    err
                );
            }
        }

        // Unterminated strings and invalid escapes
        assert!(matches!(json_parse(r#""unterminated"#), Err(JsError::SyntaxError(_))));
        assert!(matches!(json_parse(r#""bad\"#), Err(JsError::SyntaxError(_))));
        assert!(matches!(json_parse(r#""\x41""#), Err(JsError::SyntaxError(_))));
        assert!(matches!(json_parse(r#""\uD83D\uZZZZ""#), Err(JsError::SyntaxError(_))));
    }

    #[test]
    fn test_jsobject_lazy_index_transition_order_delete_reinsert_and_eq() {
        let mut obj = JsObject::new();
        let mut oracle: Vec<(String, PropertyDescriptor)> = Vec::new();

        // Cross the <16 -> >=16 lazy-index transition, overwrite, delete, and re-insert
        for i in 0..64usize {
            let k = format!("k_{:03}", i);
            let v = JsVal::Number(i as f64);
            obj.set(k.clone(), v.clone()).unwrap();
            oracle.push((k, PropertyDescriptor::data(v)));
            if i < JS_OBJECT_INDEX_THRESHOLD - 1 {
                assert!(obj.index.is_empty(), "small objects must stay unindexed");
            } else {
                assert!(!obj.index.is_empty(), "objects >= 16 keys must be indexed");
            }
        }
        assert_eq!(obj.len(), 64);

        // Overwrite existing keys: insertion order must NOT change
        for i in (0..64usize).step_by(3) {
            let k = format!("k_{:03}", i);
            let v = JsVal::Number((i * 100) as f64);
            obj.set(k.clone(), v.clone()).unwrap();
            let pos = oracle.iter().position(|(ok, _)| *ok == k).unwrap();
            oracle[pos].1.value = v;
        }

        // Delete every even key + verify backward-shift lookup integrity for all remaining keys
        for i in (0..64usize).step_by(2) {
            let k = format!("k_{:03}", i);
            assert_eq!(obj.delete(&k), Ok(true));
            let pos = oracle.iter().position(|(ok, _)| *ok == k).unwrap();
            oracle.remove(pos);
            assert!(!obj.has_own(&k));
            assert_eq!(obj.get(&k), None);
        }

        // Re-insert subset of deleted keys -> must move to the END of insertion order
        for i in (0..20usize).step_by(2) {
            let k = format!("k_{:03}", i);
            let v = JsVal::Str(format!("re_{i}"));
            obj.set(k.clone(), v.clone()).unwrap();
            oracle.push((k, PropertyDescriptor::data(v)));
        }

        // Verify exact key order, values, descriptors, and PartialEq against a fresh un-deleted object
        let expected_keys: Vec<String> = oracle.iter().map(|(k, _)| k.clone()).collect();
        assert_eq!(object_keys(&obj), expected_keys);

        let mut fresh = JsObject::new();
        for (k, d) in &oracle {
            define_property(&mut fresh, k, d.clone()).unwrap();
            assert_eq!(obj.get(k), Some(&d.value));
            assert_eq!(get_own_property_descriptor(&obj, k), Some(d.clone()));
        }
        assert_eq!(obj, fresh, "PartialEq must ignore tombstones & index layout");

        // Shrink all the way below threshold via deletes, verifying compaction & PartialEq
        for (k, _) in &oracle[5..] {
            obj.delete(k).unwrap();
        }
        let mut small_fresh = JsObject::new();
        for (k, d) in &oracle[..5] {
            define_property(&mut small_fresh, k, d.clone()).unwrap();
        }
        assert_eq!(obj.len(), 5);
        assert_eq!(obj, small_fresh);
        assert_eq!(object_keys(&obj), object_keys(&small_fresh));
    }

    #[test]
    fn test_jsobject_randomized_oracle_parity_with_churn() {
        let mut obj = JsObject::new();
        let mut oracle: Vec<(String, PropertyDescriptor)> = Vec::new();
        let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..1_200usize {
            let r = next();
            let key = match r % 10 {
                0 => format!("{}", (r >> 8) % 25), // canonical array indices
                _ => format!("p_{}", (r >> 8) % 80),
            };
            match (r >> 24) % 5 {
                0 | 1 => {
                    let val = JsVal::Number(step as f64);
                    obj.set(key.clone(), val.clone()).unwrap();
                    if let Some((_, d)) = oracle.iter_mut().find(|(k, _)| *k == key) {
                        d.value = val;
                    } else {
                        oracle.push((key, PropertyDescriptor::data(val)));
                    }
                }
                2 => {
                    let _ = obj.delete(&key).unwrap();
                    if let Some(pos) = oracle.iter().position(|(k, _)| *k == key) {
                        oracle.remove(pos);
                    }
                }
                3 => {
                    let desc = PropertyDescriptor {
                        value: JsVal::Str(format!("d_{step}")),
                        writable: true,
                        enumerable: (step % 3) != 0,
                        configurable: true,
                    };
                    define_property(&mut obj, &key, desc.clone()).unwrap();
                    if let Some((_, cur)) = oracle.iter_mut().find(|(k, _)| *k == key) {
                        *cur = desc;
                    } else {
                        oracle.push((key, desc));
                    }
                }
                _ => {
                    let expected = oracle.iter().find(|(k, _)| *k == key).map(|(_, d)| &d.value);
                    assert_eq!(obj.get(&key), expected);
                    assert_eq!(obj.has_own(&key), expected.is_some());
                }
            }
            assert_eq!(obj.len(), oracle.len());
        }

        // Check full parity on keys, values, descriptors, and equality
        let mut rebuilt = JsObject::new();
        for (k, d) in &oracle {
            define_property(&mut rebuilt, k, d.clone()).unwrap();
            assert_eq!(get_own_property_descriptor(&obj, k), Some(d.clone()));
        }
        assert_eq!(obj, rebuilt);
        assert_eq!(object_keys(&obj), object_keys(&rebuilt));
        assert_eq!(object_values(&obj), object_values(&rebuilt));
        assert_eq!(object_entries(&obj), object_entries(&rebuilt));
    }

    #[test]
    fn test_array_sort_default_stability_utf16_and_mixed_types() {
        // 1. Stability for distinct JsVal variants that share the exact same ToString() key!
        let mut obj1 = JsObject::with_id(1);
        obj1.set("tag", JsVal::Number(1.0)).unwrap();
        let mut obj2 = JsObject::with_id(2);
        obj2.set("tag", JsVal::Number(2.0)).unwrap();

        let mut arr = vec![
            JsVal::Undefined,
            JsVal::Str(String::from("42")),
            JsVal::Number(42.0),
            JsVal::Str(String::from("true")),
            JsVal::Bool(true),
            JsVal::Number(-0.0),
            JsVal::Str(String::from("0")),
            JsVal::Number(0.0),
            JsVal::Object(obj1.clone()),
            JsVal::Str(String::from("[object Object]")),
            JsVal::Object(obj2.clone()),
            JsVal::Null,
            JsVal::Str(String::from("null")),
            JsVal::Undefined,
            JsVal::Str(String::from("\u{FFFD}")),
            JsVal::Str(String::from("😀")), // U+1F600 -> [0xD83D, 0xDE00] < 0xFFFD in UTF-16!
            JsVal::Number(f64::NAN),
            JsVal::Number(f64::NEG_INFINITY),
            JsVal::Number(f64::INFINITY),
            JsVal::Number(-999_999_999_999_999.0),
            JsVal::Number(999_999_999_999_999.0),
        ];

        // Compare Schwartzian array_sort_default against reference stable sort + naive UTF-16 compare
        let mut reference = arr.clone();
        reference.sort_by(|a, b| match (a, b) {
            (JsVal::Undefined, JsVal::Undefined) => Ordering::Equal,
            (JsVal::Undefined, _) => Ordering::Greater,
            (_, JsVal::Undefined) => Ordering::Less,
            _ => a.to_js_string().encode_utf16().cmp(b.to_js_string().encode_utf16()),
        });

        array_sort_default(&mut arr);

        assert_eq!(arr.len(), reference.len());
        for (i, (got, exp)) in arr.iter().zip(reference.iter()).enumerate() {
            assert!(
                got.same_value(exp),
                "mismatch at index {}: got {:?}, expected {:?}",
                i,
                got,
                exp
            );
        }

        // Explicitly confirm UTF-16 ordering: "😀" (0xD83D) must precede "\u{FFFD}" (0xFFFD)
        let pos_emoji = arr.iter().position(|v| v == &JsVal::Str(String::from("😀"))).unwrap();
        let pos_fffd = arr.iter().position(|v| v == &JsVal::Str(String::from("\u{FFFD}"))).unwrap();
        assert!(pos_emoji < pos_fffd);

        // Explicitly confirm both Undefineds are at the end
        assert_eq!(arr[arr.len() - 1], JsVal::Undefined);
        assert_eq!(arr[arr.len() - 2], JsVal::Undefined);
    }
}
