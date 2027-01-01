//! The PDF object model (ISO 32000 7.3) and its serialisation.

use std::io::Write as _;

/// An indirect object's number and generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObjId(pub u32, pub u16);

/// A PDF object. Streams keep their bytes exactly as stored (still encoded).
#[derive(Clone, Debug, PartialEq)]
pub enum Object {
    Null,
    Bool(bool),
    Int(i64),
    Real(f64),
    Str(Vec<u8>),
    Name(Vec<u8>),
    Array(Vec<Object>),
    Dict(Dict),
    Stream(Stream),
    Ref(ObjId),
}

/// A dictionary, keeping key order so rewritten objects stay recognisable.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Dict(pub Vec<(Vec<u8>, Object)>);

/// A stream: its dictionary and its stored (encoded) bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct Stream {
    pub dict: Dict,
    pub data: Vec<u8>,
}

impl Dict {
    pub fn new() -> Dict { Dict(Vec::new()) }
    pub fn get(&self, key: &[u8]) -> Option<&Object> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    pub fn get_mut(&mut self, key: &[u8]) -> Option<&mut Object> {
        self.0.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v)
    }
    pub fn set(&mut self, key: &[u8], value: impl Into<Object>) {
        let value = value.into();
        match self.get_mut(key) {
            Some(v) => *v = value,
            None => self.0.push((key.to_vec(), value)),
        }
    }
    pub fn remove(&mut self, key: &[u8]) -> Option<Object> {
        let i = self.0.iter().position(|(k, _)| k == key)?;
        Some(self.0.remove(i).1)
    }
    pub fn with(mut self, key: &[u8], value: impl Into<Object>) -> Dict {
        self.set(key, value);
        self
    }
}

impl Object {
    pub fn name(s: &str) -> Object { Object::Name(s.as_bytes().to_vec()) }
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Object::Int(i) => Some(*i),
            Object::Real(r) => Some(*r as i64),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Object::Int(i) => Some(*i as f64),
            Object::Real(r) => Some(*r),
            _ => None,
        }
    }
    pub fn as_name(&self) -> Option<&[u8]> {
        if let Object::Name(n) = self { Some(n) } else { None }
    }
    pub fn as_str(&self) -> Option<&[u8]> {
        if let Object::Str(s) = self { Some(s) } else { None }
    }
    pub fn as_dict(&self) -> Option<&Dict> {
        match self {
            Object::Dict(d) => Some(d),
            Object::Stream(s) => Some(&s.dict),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&Vec<Object>> {
        if let Object::Array(a) = self { Some(a) } else { None }
    }
    pub fn as_ref(&self) -> Option<ObjId> {
        if let Object::Ref(r) = self { Some(*r) } else { None }
    }
}

impl From<Dict> for Object { fn from(d: Dict) -> Object { Object::Dict(d) } }
impl From<ObjId> for Object { fn from(r: ObjId) -> Object { Object::Ref(r) } }
impl From<i64> for Object { fn from(i: i64) -> Object { Object::Int(i) } }
impl From<f64> for Object { fn from(r: f64) -> Object { Object::Real(r) } }
impl From<f32> for Object { fn from(r: f32) -> Object { Object::Real(r as f64) } }
impl From<bool> for Object { fn from(b: bool) -> Object { Object::Bool(b) } }
impl From<Vec<Object>> for Object { fn from(a: Vec<Object>) -> Object { Object::Array(a) } }
impl From<Stream> for Object { fn from(s: Stream) -> Object { Object::Stream(s) } }

const DEC_PAIRS: &[u8; 200] =
    b"0001020304050607080910111213141516171819202122232425262728293031323334353637383940414243444546474849\
      5051525354555657585960616263646566676869707172737475767778798081828384858687888990919293949596979899";

const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

const HEX_PAIR: [[u8; 2]; 256] = {
    let mut t = [[0u8; 2]; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = [HEX_UPPER[i >> 4], HEX_UPPER[i & 0x0F]];
        i += 1;
    }
    t
};

const NAME_SAFE: [bool; 256] = {
    let mut t = [false; 256];
    let mut b = 0x21u8;
    while b <= 0x7e {
        let regular = !matches!(
            b,
            b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%' | b'#'
        );
        t[b as usize] = regular;
        b += 1;
    }
    t
};

const LIT_SAFE: [bool; 256] = {
    let mut t = [false; 256];
    let mut b = 0x20u8;
    while b <= 0x7e {
        t[b as usize] = !matches!(b, b'(' | b')' | b'\\');
        b += 1;
    }
    t
};

const IS_BINARY: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        if (b < 0x20 && !matches!(b, b'\n' | b'\r' | b'\t')) || b >= 0x7f {
            t[i] = 1;
        }
        i += 1;
    }
    t
};

#[inline]
pub(crate) fn push_u64(out: &mut Vec<u8>, mut v: u64) {
    let mut buf = [0u8; 20];
    let mut pos = 20usize;
    while v >= 100 {
        let rem = (v % 100) as usize * 2;
        v /= 100;
        pos -= 2;
        buf[pos] = DEC_PAIRS[rem];
        buf[pos + 1] = DEC_PAIRS[rem + 1];
    }
    if v >= 10 {
        let rem = (v as usize) * 2;
        pos -= 2;
        buf[pos] = DEC_PAIRS[rem];
        buf[pos + 1] = DEC_PAIRS[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + (v as u8);
    }
    out.extend_from_slice(&buf[pos..]);
}

#[inline]
pub(crate) fn push_i64(out: &mut Vec<u8>, v: i64) {
    if v < 0 {
        out.push(b'-');
    }
    push_u64(out, v.unsigned_abs());
}

#[inline]
pub(crate) fn push_u32(out: &mut Vec<u8>, v: u32) {
    push_u64(out, v as u64);
}

#[inline]
pub(crate) fn push_u16(out: &mut Vec<u8>, v: u16) {
    push_u64(out, v as u64);
}

#[inline]
pub(crate) fn push_usize(out: &mut Vec<u8>, v: usize) {
    push_u64(out, v as u64);
}

#[inline]
fn push_scaled4(out: &mut Vec<u8>, scaled: i64) {
    if scaled == 0 {
        out.push(b'0');
        return;
    }
    if scaled < 0 {
        out.push(b'-');
    }
    let mag = scaled.unsigned_abs();
    let int_part = mag / 10000;
    let frac = (mag % 10000) as usize;
    push_u64(out, int_part);
    if frac != 0 {
        let d01 = (frac / 100) * 2;
        let d23 = (frac % 100) * 2;
        let f = [
            b'.',
            DEC_PAIRS[d01],
            DEC_PAIRS[d01 + 1],
            DEC_PAIRS[d23],
            DEC_PAIRS[d23 + 1],
        ];
        let mut end = 5usize;
        while end > 2 && f[end - 1] == b'0' {
            end -= 1;
        }
        out.extend_from_slice(&f[..end]);
    }
}

#[inline]
fn format_i64_stack(buf: &mut [u8; 24], v: i64) -> usize {
    let mut len = 0usize;
    if v < 0 {
        buf[len] = b'-';
        len += 1;
    }
    let mut mag = v.unsigned_abs();
    let mut tmp = [0u8; 20];
    let mut pos = 20usize;
    while mag >= 100 {
        let rem = (mag % 100) as usize * 2;
        mag /= 100;
        pos -= 2;
        tmp[pos] = DEC_PAIRS[rem];
        tmp[pos + 1] = DEC_PAIRS[rem + 1];
    }
    if mag >= 10 {
        let rem = (mag as usize) * 2;
        pos -= 2;
        tmp[pos] = DEC_PAIRS[rem];
        tmp[pos + 1] = DEC_PAIRS[rem + 1];
    } else {
        pos -= 1;
        tmp[pos] = b'0' + (mag as u8);
    }
    let ilen = 20 - pos;
    buf[len..len + ilen].copy_from_slice(&tmp[pos..]);
    len + ilen
}

#[inline]
pub(crate) fn push_fmt_num_str(out: &mut String, v: f64) {
    if !v.is_finite() {
        out.push('0');
        return;
    }
    let rounded = v.round();
    if (v - rounded).abs() < 1e-6 {
        let mut buf = [0u8; 24];
        let n = format_i64_stack(&mut buf, rounded as i64);
        for &b in &buf[..n] {
            out.push(b as char);
        }
        return;
    }
    if v.abs() < 1e11 {
        let scaled = v * 10000.0;
        let r = scaled.round_ties_even();
        if (scaled - r).abs() < 0.499_999 {
            let mut buf = [0u8; 28];
            let n = format_scaled4_stack(&mut buf, r as i64);
            for &b in &buf[..n] {
                out.push(b as char);
            }
            return;
        }
    }
    let start = out.len();
    let _ = std::fmt::Write::write_fmt(out, format_args!("{v:.4}"));
    while out.len() > start && out.ends_with('0') {
        out.pop();
    }
    if out.len() > start && out.ends_with('.') {
        out.pop();
    }
    if &out[start..] == "-0" {
        out.truncate(start);
        out.push('0');
    }
}

#[inline]
fn format_scaled4_stack(buf: &mut [u8; 28], scaled: i64) -> usize {
    if scaled == 0 {
        buf[0] = b'0';
        return 1;
    }
    let mut len = 0usize;
    if scaled < 0 {
        buf[len] = b'-';
        len += 1;
    }
    let mag = scaled.unsigned_abs();
    let mut int_part = mag / 10000;
    let frac = (mag % 10000) as usize;
    let mut tmp = [0u8; 20];
    let mut pos = 20usize;
    while int_part >= 100 {
        let rem = (int_part % 100) as usize * 2;
        int_part /= 100;
        pos -= 2;
        tmp[pos] = DEC_PAIRS[rem];
        tmp[pos + 1] = DEC_PAIRS[rem + 1];
    }
    if int_part >= 10 {
        let rem = (int_part as usize) * 2;
        pos -= 2;
        tmp[pos] = DEC_PAIRS[rem];
        tmp[pos + 1] = DEC_PAIRS[rem + 1];
    } else {
        pos -= 1;
        tmp[pos] = b'0' + (int_part as u8);
    }
    let ilen = 20 - pos;
    buf[len..len + ilen].copy_from_slice(&tmp[pos..]);
    len += ilen;
    if frac != 0 {
        let d01 = (frac / 100) * 2;
        let d23 = (frac % 100) * 2;
        let f = [
            b'.',
            DEC_PAIRS[d01],
            DEC_PAIRS[d01 + 1],
            DEC_PAIRS[d23],
            DEC_PAIRS[d23 + 1],
        ];
        let mut end = 5usize;
        while end > 2 && f[end - 1] == b'0' {
            end -= 1;
        }
        buf[len..len + end].copy_from_slice(&f[..end]);
        len += end;
    }
    len
}

/// Formats a number the way content streams and objects want it: no exponent, few digits.
pub fn fmt_num(v: f64) -> String {
    let mut s = String::with_capacity(16);
    push_fmt_num_str(&mut s, v);
    s
}

#[inline]
fn write_real(out: &mut Vec<u8>, r: f64) {
    if !r.is_finite() {
        out.push(b'0');
        return;
    }
    // Exact integer in f64 (every integer in [-2^53, 2^53] round-trips bit-exact).
    let iv = r as i64;
    if (iv as f64) == r && r.abs() <= 9_007_199_254_740_992.0 {
        push_i64(out, iv);
        return;
    }
    // Exact 1..=4 decimal places: since both `scaled` (< 2^53) and `10000.0` are exact in f64,
    // IEEE-754 division `scaled / 10000.0` matches `str::parse::<f64>()` bit-for-bit.
    if r.abs() < 1e11 {
        let scaled = (r * 10000.0).round();
        if scaled / 10000.0 == r {
            push_scaled4(out, scaled as i64);
            return;
        }
    }
    // Preserve every digit when a short 4-decimal representation is not bit-exact.
    let _ = write!(out, "{r}");
}

/// Serialises one object (never the `n g obj` wrapper).
pub fn write_object(out: &mut Vec<u8>, obj: &Object) {
    match obj {
        Object::Null => out.extend_from_slice(b"null"),
        Object::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
        Object::Int(i) => push_i64(out, *i),
        // Few digits where that is exact; a number read from the file keeps all of its
        // digits when an object is rewritten (page boxes, positions).
        Object::Real(r) => write_real(out, *r),
        Object::Str(s) => write_string(out, s),
        Object::Name(n) => write_name(out, n),
        Object::Array(a) => {
            out.push(b'[');
            for (i, o) in a.iter().enumerate() {
                if i > 0 {
                    out.push(b' ');
                }
                write_object(out, o);
            }
            out.push(b']');
        }
        Object::Dict(d) => write_dict(out, d),
        Object::Stream(s) => {
            write_dict_with_length(out, &s.dict, s.data.len() as i64);
            out.extend_from_slice(b"\nstream\n");
            out.extend_from_slice(&s.data);
            out.extend_from_slice(b"\nendstream");
        }
        Object::Ref(r) => {
            push_u32(out, r.0);
            out.push(b' ');
            push_u16(out, r.1);
            out.extend_from_slice(b" R");
        }
    }
}

fn write_dict(out: &mut Vec<u8>, d: &Dict) {
    out.extend_from_slice(b"<<");
    for (k, v) in &d.0 {
        write_name(out, k);
        out.push(b' ');
        write_object(out, v);
        out.push(b' ');
    }
    out.extend_from_slice(b">>");
}

fn write_dict_with_length(out: &mut Vec<u8>, d: &Dict, length: i64) {
    out.extend_from_slice(b"<<");
    let mut wrote_length = false;
    for (k, v) in &d.0 {
        write_name(out, k);
        out.push(b' ');
        if !wrote_length && k.as_slice() == b"Length" {
            push_i64(out, length);
            wrote_length = true;
        } else {
            write_object(out, v);
        }
        out.push(b' ');
    }
    if !wrote_length {
        out.extend_from_slice(b"/Length ");
        push_i64(out, length);
        out.push(b' ');
    }
    out.extend_from_slice(b">>");
}

fn write_name(out: &mut Vec<u8>, n: &[u8]) {
    out.push(b'/');
    let mut start = 0usize;
    for (i, &b) in n.iter().enumerate() {
        if !NAME_SAFE[b as usize] {
            if i > start {
                out.extend_from_slice(&n[start..i]);
            }
            let pair = HEX_PAIR[b as usize];
            out.extend_from_slice(&[b'#', pair[0], pair[1]]);
            start = i + 1;
        }
    }
    if start < n.len() {
        out.extend_from_slice(&n[start..]);
    }
}

fn write_string(out: &mut Vec<u8>, s: &[u8]) {
    let mut binary = 0usize;
    for &b in s {
        binary += IS_BINARY[b as usize] as usize;
    }
    if binary * 4 > s.len().max(1) {
        out.reserve(s.len() * 2 + 2);
        out.push(b'<');
        let mut buf = [0u8; 64];
        for chunk in s.chunks(32) {
            for (idx, &b) in chunk.iter().enumerate() {
                let p = HEX_PAIR[b as usize];
                buf[idx * 2] = p[0];
                buf[idx * 2 + 1] = p[1];
            }
            out.extend_from_slice(&buf[..chunk.len() * 2]);
        }
        out.push(b'>');
        return;
    }
    out.reserve(s.len() + 2);
    out.push(b'(');
    let mut start = 0usize;
    for (i, &b) in s.iter().enumerate() {
        if !LIT_SAFE[b as usize] {
            if i > start {
                out.extend_from_slice(&s[start..i]);
            }
            match b {
                b'(' | b')' | b'\\' => out.extend_from_slice(&[b'\\', b]),
                b'\n' => out.extend_from_slice(b"\\n"),
                b'\r' => out.extend_from_slice(b"\\r"),
                b'\t' => out.extend_from_slice(b"\\t"),
                _ => out.extend_from_slice(&[
                    b'\\',
                    b'0' + (b >> 6),
                    b'0' + ((b >> 3) & 7),
                    b'0' + (b & 7),
                ]),
            }
            start = i + 1;
        }
    }
    if start < s.len() {
        out.extend_from_slice(&s[start..]);
    }
    out.push(b')');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::Parser;

    #[test]
    fn objects_survive_write_then_parse() {
        let d = Dict::new()
            .with(b"Name With#Space", Object::name("A/B"))
            .with(b"S", Object::Str(b"(paren) \\ back\nslash\x01".to_vec()))
            .with(b"Bin", Object::Str(vec![0xFE, 0xFF, 0, 0x41, 0x4E, 0x2D]))
            .with(
                b"N",
                Object::Array(vec![
                    Object::Int(-3),
                    Object::Real(0.125),
                    Object::Real(-0.5),
                    Object::Bool(true),
                    Object::Ref(ObjId(12, 3)),
                ]),
            );
        let mut out = Vec::new();
        write_object(&mut out, &Object::Dict(d.clone()));
        let back = Parser::new(&out, 0).object(&|_| None, 0).unwrap();
        assert_eq!(back, Object::Dict(d));
        assert_eq!(fmt_num(1.0 / 3.0), "0.3333");
        assert_eq!(fmt_num(-0.00001), "0");
    }

    #[test]
    fn stream_length_fallback() {
        let src = b"7 0 obj << /Length 999 >> stream\nabc\nendstream endobj";
        let (id, o) = Parser::new(src, 0).indirect(&|_| None).unwrap();
        assert_eq!(id, ObjId(7, 0));
        let Object::Stream(s) = o else { panic!() };
        assert_eq!(s.data, b"abc");
    }
}
