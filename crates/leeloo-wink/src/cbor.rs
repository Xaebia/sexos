// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! The small part of CBOR (RFC 8949) that CTAP2 uses: unsigned and negative integers,
//! byte and text strings, arrays, maps, booleans and null. Definite lengths only.
//!
//! [`Value::encode`] writes maps in the order given; CTAP2 wants canonical order (integer
//! keys ascending, then text keys shorter first), so builders here list keys that way.

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::{Error, Result};

/// Nesting deeper than this is refused (CTAP2 messages are at most four levels deep).
const MAX_DEPTH: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Value {
    Uint(u64),
    /// A negative integer: the value is `-1 - n`.
    Neg(u64),
    Bytes(Vec<u8>),
    Text(String),
    Array(Vec<Value>),
    Map(Vec<(Value, Value)>),
    Bool(bool),
    Null,
}

impl Value {
    pub fn int(v: i64) -> Value {
        if v >= 0 { Value::Uint(v as u64) } else { Value::Neg((-1 - v) as u64) }
    }
    pub fn text(s: &str) -> Value { Value::Text(String::from(s)) }
    pub fn bytes(b: &[u8]) -> Value { Value::Bytes(b.to_vec()) }

    pub fn as_int(&self) -> Option<i64> {
        match *self {
            Value::Uint(v) if v <= i64::MAX as u64 => Some(v as i64),
            Value::Neg(n) if n <= i64::MAX as u64 => Some(-1 - n as i64),
            _ => None,
        }
    }
    pub fn as_bytes(&self) -> Option<&[u8]> {
        if let Value::Bytes(b) = self { Some(b) } else { None }
    }
    pub fn as_text(&self) -> Option<&str> {
        if let Value::Text(s) = self { Some(s) } else { None }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Value::Bool(b) = self { Some(*b) } else { None }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        if let Value::Array(a) = self { Some(a) } else { None }
    }
    pub fn as_map(&self) -> Option<&[(Value, Value)]> {
        if let Value::Map(m) = self { Some(m) } else { None }
    }
    /// The value under integer key `k` of a map.
    pub fn get(&self, k: i64) -> Option<&Value> {
        self.as_map()?.iter().find(|(key, _)| key.as_int() == Some(k)).map(|(_, v)| v)
    }
    /// The value under text key `k` of a map.
    pub fn get_text(&self, k: &str) -> Option<&Value> {
        self.as_map()?.iter().find(|(key, _)| key.as_text() == Some(k)).map(|(_, v)| v)
    }

    pub fn encoded_len(&self) -> usize {
        match self {
            Value::Uint(v) | Value::Neg(v) => head_len(*v),
            Value::Bytes(b) => head_len(b.len() as u64) + b.len(),
            Value::Text(s) => head_len(s.len() as u64) + s.len(),
            Value::Array(a) => {
                head_len(a.len() as u64) + a.iter().map(Value::encoded_len).sum::<usize>()
            }
            Value::Map(m) => {
                head_len(m.len() as u64)
                    + m.iter().map(|(k, v)| k.encoded_len() + v.encoded_len()).sum::<usize>()
            }
            Value::Bool(_) | Value::Null => 1,
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_len());
        self.encode_into(&mut out);
        out
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) {
        match self {
            Value::Uint(v) => write_head(out, 0, *v),
            Value::Neg(n) => write_head(out, 1, *n),
            Value::Bytes(b) => write_bytes(out, b),
            Value::Text(s) => write_text(out, s),
            Value::Array(a) => {
                write_head(out, 4, a.len() as u64);
                for v in a {
                    v.encode_into(out);
                }
            }
            Value::Map(m) => {
                write_head(out, 5, m.len() as u64);
                for (k, v) in m {
                    k.encode_into(out);
                    v.encode_into(out);
                }
            }
            Value::Bool(false) => out.push(0xF4),
            Value::Bool(true) => out.push(0xF5),
            Value::Null => out.push(0xF6),
        }
    }

    pub(crate) fn into_bytes(self) -> Option<Vec<u8>> {
        if let Value::Bytes(b) = self { Some(b) } else { None }
    }

    pub(crate) fn into_text(self) -> Option<String> {
        if let Value::Text(s) = self { Some(s) } else { None }
    }

    pub(crate) fn into_array(self) -> Option<Vec<Value>> {
        if let Value::Array(a) = self { Some(a) } else { None }
    }

    pub(crate) fn into_map(self) -> Option<Vec<(Value, Value)>> {
        if let Value::Map(m) = self { Some(m) } else { None }
    }

    /// Decodes exactly one value that fills `bytes`.
    pub fn decode(bytes: &[u8]) -> Result<Value> {
        let (v, rest) = Value::decode_prefix(bytes)?;
        if !rest.is_empty() { return Err(Error::Malformed) }
        Ok(v)
    }

    /// Decodes one value from the front of `bytes`; returns it and what follows.
    pub fn decode_prefix(bytes: &[u8]) -> Result<(Value, &[u8])> {
        let mut r = Reader::new(bytes);
        let v = r.value(0)?;
        Ok((v, &bytes[r.at..]))
    }
}

pub(crate) fn take_int_key(m: &mut Vec<(Value, Value)>, k: i64) -> Option<Value> {
    let idx = m.iter().position(|(key, _)| key.as_int() == Some(k))?;
    Some(m.swap_remove(idx).1)
}

pub(crate) fn take_text_key(m: &mut Vec<(Value, Value)>, k: &str) -> Option<Value> {
    let idx = m.iter().position(|(key, _)| key.as_text() == Some(k))?;
    Some(m.swap_remove(idx).1)
}

#[inline(always)]
pub(crate) const fn head_len(v: u64) -> usize {
    if v < 24 { 1 }
    else if v <= 0xFF { 2 }
    else if v <= 0xFFFF { 3 }
    else if v <= 0xFFFF_FFFF { 5 }
    else { 9 }
}

#[inline(always)]
pub(crate) const fn int_len(v: i64) -> usize {
    if v >= 0 { head_len(v as u64) } else { head_len((-1 - v) as u64) }
}

#[inline(always)]
pub(crate) const fn bytes_len(len: usize) -> usize {
    head_len(len as u64) + len
}

#[inline(always)]
pub(crate) const fn text_len(s: &str) -> usize {
    head_len(s.len() as u64) + s.len()
}

#[inline]
pub(crate) fn write_head(out: &mut Vec<u8>, major: u8, v: u64) {
    let m = major << 5;
    if v < 24 {
        out.push(m | v as u8);
    } else if v <= 0xFF {
        out.extend_from_slice(&[m | 24, v as u8]);
    } else if v <= 0xFFFF {
        let b = (v as u16).to_be_bytes();
        out.extend_from_slice(&[m | 25, b[0], b[1]]);
    } else if v <= 0xFFFF_FFFF {
        let b = (v as u32).to_be_bytes();
        out.extend_from_slice(&[m | 26, b[0], b[1], b[2], b[3]]);
    } else {
        let b = v.to_be_bytes();
        out.extend_from_slice(&[m | 27, b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    }
}

#[inline]
pub(crate) fn write_uint(out: &mut Vec<u8>, v: u64) {
    write_head(out, 0, v);
}

#[inline]
pub(crate) fn write_int(out: &mut Vec<u8>, v: i64) {
    if v >= 0 { write_head(out, 0, v as u64); } else { write_head(out, 1, (-1 - v) as u64); }
}

#[inline]
pub(crate) fn write_bytes(out: &mut Vec<u8>, b: &[u8]) {
    write_head(out, 2, b.len() as u64);
    out.extend_from_slice(b);
}

#[inline]
pub(crate) fn write_text(out: &mut Vec<u8>, s: &str) {
    write_head(out, 3, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

#[inline]
pub(crate) fn write_array_head(out: &mut Vec<u8>, len: usize) {
    write_head(out, 4, len as u64);
}

#[inline]
pub(crate) fn write_map_head(out: &mut Vec<u8>, len: usize) {
    write_head(out, 5, len as u64);
}

#[inline]
pub(crate) fn write_bool(out: &mut Vec<u8>, b: bool) {
    out.push(if b { 0xF5 } else { 0xF4 });
}

/// Fixed-capacity stack CBOR writer (zero heap allocations for small protocol maps).
#[cfg(feature = "crypto")]
pub(crate) struct StackWriter<const N: usize> {
    buf: [u8; N],
    len: usize,
}

#[cfg(feature = "crypto")]
impl<const N: usize> StackWriter<N> {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self { buf: [0u8; N], len: 0 }
    }
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }
    #[inline]
    fn push(&mut self, b: u8) {
        self.buf[self.len] = b;
        self.len += 1;
    }
    #[inline]
    fn extend(&mut self, s: &[u8]) {
        self.buf[self.len..self.len + s.len()].copy_from_slice(s);
        self.len += s.len();
    }
    #[inline]
    pub(crate) fn write_head(&mut self, major: u8, v: u64) {
        let m = major << 5;
        if v < 24 {
            self.push(m | v as u8);
        } else if v <= 0xFF {
            self.extend(&[m | 24, v as u8]);
        } else if v <= 0xFFFF {
            let b = (v as u16).to_be_bytes();
            self.extend(&[m | 25, b[0], b[1]]);
        } else if v <= 0xFFFF_FFFF {
            let b = (v as u32).to_be_bytes();
            self.extend(&[m | 26, b[0], b[1], b[2], b[3]]);
        } else {
            let b = v.to_be_bytes();
            self.extend(&[m | 27, b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        }
    }
    #[inline]
    pub(crate) fn write_uint(&mut self, v: u64) { self.write_head(0, v); }
    #[inline]
    pub(crate) fn write_bytes(&mut self, b: &[u8]) { self.write_head(2, b.len() as u64); self.extend(b); }
    #[inline]
    pub(crate) fn write_text(&mut self, s: &str) { self.write_head(3, s.len() as u64); self.extend(s.as_bytes()); }
    #[inline]
    pub(crate) fn write_map_head(&mut self, len: usize) { self.write_head(5, len as u64); }
    #[inline]
    pub(crate) fn write_bool(&mut self, b: bool) { self.push(if b { 0xF5 } else { 0xF4 }); }
}

/// Zero-allocation parsed COSE key fields for flat integer-keyed COSE maps.
pub(crate) struct RawCoseKey<'a> {
    pub(crate) kty: Option<i64>,
    pub(crate) alg: Option<i64>,
    pub(crate) crv: Option<i64>,
    pub(crate) x: Option<&'a [u8]>,
    pub(crate) y: Option<&'a [u8]>,
}

/// Fast zero-allocation prefix decoder for flat integer-keyed COSE key maps (<= 16 entries).
/// Returns `None` if the map has > 16 entries, non-integer keys, tags, or nested values,
/// letting the caller fall back to `Value::decode_prefix`.
pub(crate) fn decode_cose_key_prefix(bytes: &[u8]) -> Option<Result<(RawCoseKey<'_>, &[u8])>> {
    let mut r = Reader::new(bytes);
    let ib = match r.byte() {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let (major, info) = (ib >> 5, ib & 0x1F);
    if major != 5 {
        return None;
    }
    let n = match r.len(info, 2) {
        Ok(n) => n,
        Err(e) => return Some(Err(e)),
    };
    if n > LINEAR_DUP_LIMIT {
        return None;
    }
    let mut seen = [0i64; LINEAR_DUP_LIMIT];
    let mut seen_len = 0usize;
    let mut out = RawCoseKey { kty: None, alg: None, crv: None, x: None, y: None };
    for _ in 0..n {
        let kib = match r.byte() {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
        };
        let (kmaj, kinfo) = (kib >> 5, kib & 0x1F);
        let key: i64 = match kmaj {
            0 => {
                let v = match r.arg(kinfo) { Ok(v) => v, Err(e) => return Some(Err(e)) };
                if v > i64::MAX as u64 { return None; }
                v as i64
            }
            1 => {
                let v = match r.arg(kinfo) { Ok(v) => v, Err(e) => return Some(Err(e)) };
                if v > i64::MAX as u64 { return None; }
                -1 - v as i64
            }
            _ => return None,
        };
        if seen[..seen_len].contains(&key) {
            return Some(Err(Error::Malformed));
        }
        seen[seen_len] = key;
        seen_len += 1;

        let vib = match r.byte() {
            Ok(b) => b,
            Err(e) => return Some(Err(e)),
        };
        let (vmaj, vinfo) = (vib >> 5, vib & 0x1F);
        match vmaj {
            0 => {
                let v = match r.arg(vinfo) { Ok(v) => v, Err(e) => return Some(Err(e)) };
                let iv = if v <= i64::MAX as u64 { Some(v as i64) } else { None };
                match key {
                    1 => out.kty = iv,
                    3 => out.alg = iv,
                    -1 => out.crv = iv,
                    _ => {}
                }
            }
            1 => {
                let v = match r.arg(vinfo) { Ok(v) => v, Err(e) => return Some(Err(e)) };
                let iv = if v <= i64::MAX as u64 { Some(-1 - v as i64) } else { None };
                match key {
                    1 => out.kty = iv,
                    3 => out.alg = iv,
                    -1 => out.crv = iv,
                    _ => {}
                }
            }
            2 => {
                let blen = match r.len(vinfo, 1) { Ok(l) => l, Err(e) => return Some(Err(e)) };
                let b = match r.take(blen) { Ok(b) => b, Err(e) => return Some(Err(e)) };
                match key {
                    -2 => out.x = Some(b),
                    -3 => out.y = Some(b),
                    _ => {}
                }
            }
            3 => {
                let slen = match r.len(vinfo, 1) { Ok(l) => l, Err(e) => return Some(Err(e)) };
                let s = match r.take(slen) { Ok(b) => b, Err(e) => return Some(Err(e)) };
                if core::str::from_utf8(s).is_err() {
                    return Some(Err(Error::Malformed));
                }
            }
            7 => match vinfo {
                20..=22 => {}
                _ => return Some(Err(Error::Malformed)),
            },
            _ => return None,
        }
    }
    Some(Ok((out, &bytes[r.at..])))
}

const LINEAR_DUP_LIMIT: usize = 16;
const MAX_HASH_PROBES: usize = 128;

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn hash_bytes(h: &mut u64, tag: u8, bytes: &[u8]) {
    *h = mix64(*h ^ tag as u64);
    *h = mix64(*h ^ (bytes.len() as u64));
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        *h = mix64(*h ^ u64::from_le_bytes(c.try_into().unwrap()));
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        *h = mix64(*h ^ u64::from_le_bytes(tail));
    }
}

fn hash_into(v: &Value, h: &mut u64) {
    match v {
        Value::Uint(x) => {
            *h = mix64(*h ^ 0x11);
            *h = mix64(*h ^ *x);
        }
        Value::Neg(x) => {
            *h = mix64(*h ^ 0x22);
            *h = mix64(*h ^ *x);
        }
        Value::Bytes(b) => hash_bytes(h, 0x33, b),
        Value::Text(s) => hash_bytes(h, 0x44, s.as_bytes()),
        Value::Array(a) => {
            *h = mix64(*h ^ 0x55);
            *h = mix64(*h ^ (a.len() as u64));
            for x in a {
                hash_into(x, h);
            }
        }
        Value::Map(m) => {
            *h = mix64(*h ^ 0x66);
            *h = mix64(*h ^ (m.len() as u64));
            for (k, val) in m {
                hash_into(k, h);
                hash_into(val, h);
            }
        }
        Value::Bool(b) => {
            *h = mix64(*h ^ 0x77);
            *h = mix64(*h ^ (*b as u64));
        }
        Value::Null => *h = mix64(*h ^ 0x88),
    }
}

fn hash_value(v: &Value, seed: u64) -> u64 {
    let mut h = seed;
    hash_into(v, &mut h);
    mix64(h)
}

#[derive(Clone, PartialEq, Eq)]
struct OrdValue(Value);

impl Ord for OrdValue {
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_value(&self.0, &other.0)
    }
}

impl PartialOrd for OrdValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn value_rank(v: &Value) -> u8 {
    match v {
        Value::Uint(_) => 0,
        Value::Neg(_) => 1,
        Value::Bytes(_) => 2,
        Value::Text(_) => 3,
        Value::Array(_) => 4,
        Value::Map(_) => 5,
        Value::Bool(_) => 6,
        Value::Null => 7,
    }
}

fn cmp_value(a: &Value, b: &Value) -> Ordering {
    match (a, b) {
        (Value::Uint(x), Value::Uint(y)) => x.cmp(y),
        (Value::Neg(x), Value::Neg(y)) => x.cmp(y),
        (Value::Bytes(x), Value::Bytes(y)) => x.cmp(y),
        (Value::Text(x), Value::Text(y)) => x.cmp(y),
        (Value::Array(x), Value::Array(y)) => {
            for (ax, by) in x.iter().zip(y.iter()) {
                let c = cmp_value(ax, by);
                if c != Ordering::Equal {
                    return c;
                }
            }
            x.len().cmp(&y.len())
        }
        (Value::Map(x), Value::Map(y)) => {
            for ((ak, av), (bk, bv)) in x.iter().zip(y.iter()) {
                let ck = cmp_value(ak, bk);
                if ck != Ordering::Equal {
                    return ck;
                }
                let cv = cmp_value(av, bv);
                if cv != Ordering::Equal {
                    return cv;
                }
            }
            x.len().cmp(&y.len())
        }
        (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
        (Value::Null, Value::Null) => Ordering::Equal,
        _ => value_rank(a).cmp(&value_rank(b)),
    }
}

enum MapDupGuard {
    Linear { seed: u64 },
    Hashed { seed: u64, slots: Vec<u32>, hashes: Vec<u64> },
    Tree(BTreeSet<OrdValue>),
}

fn probe_empty(slots: &[u32], hash: u64) -> usize {
    let mask = slots.len() - 1;
    let mut pos = (hash as usize) & mask;
    while slots[pos] != u32::MAX {
        pos = (pos + 1) & mask;
    }
    pos
}

impl MapDupGuard {
    fn new(seed: u64) -> Self {
        MapDupGuard::Linear { seed }
    }

    fn upgrade_to_tree(&mut self, m: &[(Value, Value)]) {
        let mut set = BTreeSet::new();
        for (old_k, _) in m {
            set.insert(OrdValue(old_k.clone()));
        }
        *self = MapDupGuard::Tree(set);
    }

    fn check_unique(&mut self, m: &[(Value, Value)], k: &Value) -> Result<u64> {
        match self {
            MapDupGuard::Linear { .. } => {
                if m.iter().any(|(old, _)| *old == *k) {
                    return Err(Error::Malformed);
                }
                Ok(0)
            }
            MapDupGuard::Hashed { seed, slots, hashes } => {
                let h = hash_value(k, *seed);
                let mask = slots.len() - 1;
                let mut pos = (h as usize) & mask;
                let mut probes = 0usize;
                loop {
                    let slot = slots[pos];
                    if slot == u32::MAX {
                        return Ok(h);
                    }
                    let idx = slot as usize;
                    if hashes[idx] == h && m[idx].0 == *k {
                        return Err(Error::Malformed);
                    }
                    probes += 1;
                    if probes > MAX_HASH_PROBES {
                        self.upgrade_to_tree(m);
                        if let MapDupGuard::Tree(set) = self {
                            if set.contains(&OrdValue(k.clone())) {
                                return Err(Error::Malformed);
                            }
                        }
                        return Ok(0);
                    }
                    pos = (pos + 1) & mask;
                }
            }
            MapDupGuard::Tree(set) => {
                if set.contains(&OrdValue(k.clone())) {
                    return Err(Error::Malformed);
                }
                Ok(0)
            }
        }
    }

    fn record(&mut self, idx: usize, m: &[(Value, Value)], h: u64) {
        match self {
            MapDupGuard::Linear { seed } => {
                if m.len() >= LINEAR_DUP_LIMIT {
                    let seed = *seed;
                    let mut slots = vec![u32::MAX; 64];
                    let mut hashes = Vec::with_capacity(64);
                    for (i, (old_k, _)) in m.iter().enumerate() {
                        let kh = hash_value(old_k, seed);
                        hashes.push(kh);
                        let pos = probe_empty(&slots, kh);
                        slots[pos] = i as u32;
                    }
                    *self = MapDupGuard::Hashed { seed, slots, hashes };
                }
            }
            MapDupGuard::Hashed { slots, hashes, .. } => {
                if idx >= u32::MAX as usize {
                    self.upgrade_to_tree(m);
                    return;
                }
                if (hashes.len() + 1) * 2 >= slots.len() {
                    let mut new_slots = vec![u32::MAX; slots.len() * 2];
                    for (i, &kh) in hashes.iter().enumerate() {
                        let pos = probe_empty(&new_slots, kh);
                        new_slots[pos] = i as u32;
                    }
                    *slots = new_slots;
                }
                hashes.push(h);
                let pos = probe_empty(slots, h);
                slots[pos] = idx as u32;
            }
            MapDupGuard::Tree(set) => {
                set.insert(OrdValue(m[idx].0.clone()));
            }
        }
    }
}

struct Reader<'a> { b: &'a [u8], at: usize, seed: u64 }

impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        let stack_salt = (&b as *const &[u8] as usize) as u64;
        let ptr_salt = (b.as_ptr() as usize) as u64;
        let seed = mix64(stack_salt ^ ptr_salt.rotate_left(13) ^ (b.len() as u64));
        Reader { b, at: 0, seed }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).ok_or(Error::Malformed)?;
        let s = self.b.get(self.at..end).ok_or(Error::Malformed)?;
        self.at = end;
        Ok(s)
    }
    fn byte(&mut self) -> Result<u8> { Ok(self.take(1)?[0]) }
    fn arg(&mut self, info: u8) -> Result<u64> {
        Ok(match info {
            0..=23 => info as u64,
            24 => self.byte()? as u64,
            25 => u16::from_be_bytes(self.take(2)?.try_into().unwrap()) as u64,
            26 => u32::from_be_bytes(self.take(4)?.try_into().unwrap()) as u64,
            27 => u64::from_be_bytes(self.take(8)?.try_into().unwrap()),
            _ => return Err(Error::Malformed), // indefinite lengths and reserved values
        })
    }
    fn len(&mut self, info: u8, min_bytes_per_elem: u64) -> Result<usize> {
        let n = self.arg(info)?;
        let rem = (self.b.len() - self.at) as u64;
        // Every entry requires at least `min_bytes_per_elem` bytes (1 for arrays/strings, 2 for maps).
        if n > rem / min_bytes_per_elem { return Err(Error::Malformed) }
        Ok(n as usize)
    }
    fn value(&mut self, depth: usize) -> Result<Value> {
        if depth > MAX_DEPTH { return Err(Error::Malformed) }
        let ib = self.byte()?;
        let (major, info) = (ib >> 5, ib & 0x1F);
        Ok(match major {
            0 => Value::Uint(self.arg(info)?),
            1 => Value::Neg(self.arg(info)?),
            2 => { let n = self.len(info, 1)?; Value::Bytes(self.take(n)?.to_vec()) }
            3 => {
                let n = self.len(info, 1)?;
                let s = core::str::from_utf8(self.take(n)?).map_err(|_| Error::Malformed)?;
                Value::Text(String::from(s))
            }
            4 => {
                let n = self.len(info, 1)?;
                let mut a = Vec::with_capacity(n.min(64));
                for _ in 0..n { a.push(self.value(depth + 1)?) }
                Value::Array(a)
            }
            5 => {
                let n = self.len(info, 2)?;
                let mut m = Vec::with_capacity(n.min(64));
                let mut dup = MapDupGuard::new(self.seed ^ (depth as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                for _ in 0..n {
                    let k = self.value(depth + 1)?;
                    let h = dup.check_unique(&m, &k)?;
                    let v = self.value(depth + 1)?;
                    let idx = m.len();
                    m.push((k, v));
                    dup.record(idx, &m, h);
                }
                Value::Map(m)
            }
            6 => { self.arg(info)?; self.value(depth + 1)? } // tags: keep the tagged value
            7 => match info {
                20 => Value::Bool(false),
                21 => Value::Bool(true),
                22 => Value::Null,
                _ => return Err(Error::Malformed),
            },
            _ => unreachable!(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn rfc8949_examples() {
        assert_eq!(Value::Uint(0).encode(), [0x00]);
        assert_eq!(Value::Uint(24).encode(), [0x18, 0x18]);
        assert_eq!(Value::Uint(1000).encode(), [0x19, 0x03, 0xe8]);
        assert_eq!(Value::Uint(1_000_000_000_000).encode(), [0x1b, 0, 0, 0, 0xe8, 0xd4, 0xa5, 0x10, 0]);
        assert_eq!(Value::int(-1).encode(), [0x20]);
        assert_eq!(Value::int(-1000).encode(), [0x39, 0x03, 0xe7]);
        assert_eq!(Value::text("IETF").encode(), [0x64, 0x49, 0x45, 0x54, 0x46]);
        let m = Value::Map(vec![(Value::Uint(1), Value::Uint(2)), (Value::Uint(3), Value::Uint(4))]);
        assert_eq!(m.encode(), [0xa2, 0x01, 0x02, 0x03, 0x04]);
        assert_eq!(Value::decode(&m.encode()).unwrap(), m);
    }

    #[test]
    fn refuses_truncated_indefinite_and_duplicate_keys() {
        assert!(Value::decode(&[0x42, 0x01]).is_err());
        assert!(Value::decode(&[0x5f, 0xff]).is_err());
        assert!(Value::decode(&[0xa2, 0x01, 0x02, 0x01, 0x03]).is_err());
        assert!(Value::decode(&[0x9b, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]).is_err());
        assert!(Value::decode(&[0x01, 0x01]).is_err());
    }

    #[test]
    fn variant_tag_separation_and_tree_fallback_reject_duplicates() {
        // Variant tag must be mixed independently of payload so Uint(0x00) != Neg(0x33) for all seeds.
        for seed in [0u64, 1, 0x9e37_79b9_7f4a_7c15, u64::MAX] {
            assert_ne!(hash_value(&Value::Uint(0x00), seed), hash_value(&Value::Neg(0x33), seed));
            assert_ne!(hash_value(&Value::Bool(false), seed), hash_value(&Value::Uint(0x77 ^ 0x11), seed));
        }

        // Exercise MapDupGuard::Hashed -> Tree fallback when probes exceed MAX_HASH_PROBES.
        let mut m: Vec<(Value, Value)> = (0..130u64).map(|i| (Value::Uint(i), Value::Null)).collect();
        let seed = 0x1234_5678u64;
        let k_new = Value::Uint(999);
        let h_target = hash_value(&k_new, seed);
        let mask = 255usize;
        let start = (h_target as usize) & mask;
        let mut slots = vec![u32::MAX; 256];
        let mut hashes = vec![0u64; 130];
        // Pack 130 consecutive slots starting at `k_new`'s bucket with distinct hashes to force >128 probes.
        for offset in 0..130usize {
            let pos = (start + offset) & mask;
            slots[pos] = offset as u32;
            hashes[offset] = h_target.wrapping_add(offset as u64 + 1);
        }
        let mut guard = MapDupGuard::Hashed { seed, slots, hashes };

        // New key exceeds MAX_HASH_PROBES, triggers upgrade to MapDupGuard::Tree, and is accepted.
        let h = guard.check_unique(&m, &k_new).unwrap();
        assert!(matches!(guard, MapDupGuard::Tree(_)));
        let idx = m.len();
        m.push((k_new.clone(), Value::Null));
        guard.record(idx, &m, h);

        // Once in Tree mode, both earlier keys and the newly inserted key are rejected as duplicates.
        assert_eq!(guard.check_unique(&m, &Value::Uint(0)), Err(Error::Malformed));
        assert_eq!(guard.check_unique(&m, &k_new), Err(Error::Malformed));
        let k_other = Value::Array(vec![Value::Uint(1), Value::Text(String::from("x"))]);
        assert!(guard.check_unique(&m, &k_other).is_ok());

        // Verify OrdValue total order matches Value::PartialEq across all variants.
        let all = [
            Value::Uint(0),
            Value::Uint(1),
            Value::Neg(0),
            Value::Neg(1),
            Value::Bytes(vec![]),
            Value::Bytes(vec![1]),
            Value::text(""),
            Value::text("a"),
            Value::Array(vec![]),
            Value::Array(vec![Value::Uint(1)]),
            Value::Map(vec![]),
            Value::Map(vec![(Value::Uint(1), Value::Null)]),
            Value::Bool(false),
            Value::Bool(true),
            Value::Null,
        ];
        for (i, a) in all.iter().enumerate() {
            for (j, b) in all.iter().enumerate() {
                assert_eq!(OrdValue(a.clone()).cmp(&OrdValue(b.clone())), i.cmp(&j));
            }
        }
    }
}
