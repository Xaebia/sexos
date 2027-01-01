//! Reading a PDF file: the cross-reference chain, object streams, and repair.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

use crate::cos::{Dict, ObjId, Object, Stream};
use crate::parse::{find, is_white, rfind, Parser};
use crate::{filters, Error};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Entry {
    Free,
    Offset(usize, u16),
    Compressed(u32, u32),
}

/// Indexed cross-reference table: O(1) dense array lookup for normal object numbers
/// (bounded proportionally to file size to prevent sparse-ID OOM DoS) with a `BTreeMap`
/// overflow for arbitrarily large object numbers.
const DENSE_MAX: usize = 1 << 20;

pub(crate) struct XrefTable {
    dense: Vec<Option<Entry>>,
    sparse: BTreeMap<u32, Entry>,
    dense_cap: u32,
    max_id: u32,
    has_any: bool,
}

impl XrefTable {
    pub(crate) fn new(file_len: usize) -> Self {
        let dense_cap = (file_len / 2).saturating_add(256).min(DENSE_MAX) as u32;
        Self {
            dense: Vec::new(),
            sparse: BTreeMap::new(),
            dense_cap,
            max_id: 0,
            has_any: false,
        }
    }

    #[inline]
    pub(crate) fn get(&self, num: u32) -> Option<&Entry> {
        if num < self.dense_cap {
            self.dense.get(num as usize).and_then(Option::as_ref)
        } else {
            self.sparse.get(&num)
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, num: u32, entry: Entry) {
        if num < self.dense_cap {
            let idx = num as usize;
            if idx >= self.dense.len() {
                self.dense.resize(idx + 1, None);
            }
            self.dense[idx] = Some(entry);
        } else {
            self.sparse.insert(num, entry);
        }
        if !self.has_any || num > self.max_id {
            self.max_id = num;
            self.has_any = true;
        }
    }

    #[inline]
    pub(crate) fn insert_if_absent(&mut self, num: u32, entry: Entry) {
        if num < self.dense_cap {
            let idx = num as usize;
            if idx < self.dense.len() {
                if self.dense[idx].is_some() {
                    return;
                }
            } else {
                self.dense.resize(idx + 1, None);
            }
            self.dense[idx] = Some(entry);
        } else if self.sparse.contains_key(&num) {
            return;
        } else {
            self.sparse.insert(num, entry);
        }
        if !self.has_any || num > self.max_id {
            self.max_id = num;
            self.has_any = true;
        }
    }

    pub(crate) fn clear(&mut self) {
        self.dense.clear();
        self.sparse.clear();
        self.max_id = 0;
        self.has_any = false;
    }

    #[inline]
    pub(crate) fn max_key(&self) -> Option<u32> {
        self.has_any.then_some(self.max_id)
    }

    pub(crate) fn keys(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.dense.len() + self.sparse.len());
        for (i, slot) in self.dense.iter().enumerate() {
            if slot.is_some() {
                out.push(i as u32);
            }
        }
        out.extend(self.sparse.keys().copied());
        out
    }

    pub(crate) fn iter_non_free(&self) -> impl Iterator<Item = (u32, Entry)> + '_ {
        let dense_iter = self.dense.iter().enumerate().filter_map(|(i, slot)| {
            let e = (*slot)?;
            (!matches!(e, Entry::Free)).then_some((i as u32, e))
        });
        let sparse_iter = self
            .sparse
            .iter()
            .filter(|(_, e)| !matches!(e, Entry::Free))
            .map(|(&k, &v)| (k, v));
        dense_iter.chain(sparse_iter)
    }
}

/// How the newest cross-reference section of the file is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XrefStyle {
    /// A classic `xref` table and `trailer` dictionary.
    Table,
    /// A cross-reference stream (PDF 1.5).
    Stream,
    /// The cross-reference data was broken and rebuilt by scanning; a save appends a full table.
    Repaired,
}

struct ObjStm {
    data: Vec<u8>,
    first: usize,
    offsets: Vec<(u32, usize)>,
}

pub(crate) struct Document {
    pub data: Vec<u8>,
    pub xref: XrefTable,
    pub trailer: Dict,
    pub style: XrefStyle,
    /// Offset of the newest cross-reference section (`startxref`), for `/Prev`.
    pub startxref: usize,
    pub size: u32,
    objstms: RefCell<HashMap<u32, Rc<ObjStm>>>,
    /// Object stream numbers currently being loaded, to break cyclic `/Length` references.
    active_objstms: RefCell<HashSet<u32>>,
    /// Reusable Flate decompressor state across XRef streams and ObjStms.
    inflate_scratch: RefCell<Option<filters::InflateScratch>>,
    /// The standard security handler of an encrypted file (opened with the empty password).
    pub(crate) security: Option<crate::crypt::Security>,
}

struct ActiveObjStmGuard<'a> {
    set: &'a RefCell<HashSet<u32>>,
    num: u32,
}

impl Drop for ActiveObjStmGuard<'_> {
    fn drop(&mut self) {
        self.set.borrow_mut().remove(&self.num);
    }
}

#[inline]
fn parse_trimmed_u64(s: &[u8]) -> Option<u64> {
    let mut start = 0usize;
    let mut end = s.len();
    while start < end {
        let b = s[start];
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b'\x0b' | b'\x0c') {
            start += 1;
        } else if b >= 0x80 {
            return std::str::from_utf8(s).ok()?.trim().parse::<u64>().ok();
        } else {
            break;
        }
    }
    while end > start {
        let b = s[end - 1];
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b'\x0b' | b'\x0c') {
            end -= 1;
        } else if b >= 0x80 {
            return std::str::from_utf8(s).ok()?.trim().parse::<u64>().ok();
        } else {
            break;
        }
    }
    if start == end {
        return None;
    }
    let mut acc = 0u64;
    for &b in &s[start..end] {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(d as u64)?;
    }
    Some(acc)
}

#[inline(always)]
fn read_be(bytes: &[u8]) -> u64 {
    match bytes.len() {
        0 => 0,
        1 => bytes[0] as u64,
        2 => u16::from_be_bytes([bytes[0], bytes[1]]) as u64,
        3 => ((bytes[0] as u64) << 16) | ((bytes[1] as u64) << 8) | (bytes[2] as u64),
        4 => u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as u64,
        8 => u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]),
        _ => bytes.iter().fold(0u64, |acc, &b| (acc << 8) | (b as u64)),
    }
}

impl Document {
    pub fn load(data: Vec<u8>) -> Result<Document, Error> {
        if find(&data[..data.len().min(1024)], b"%PDF-").is_none() {
            return Err(Error::NotPdf);
        }
        let xref = XrefTable::new(data.len());
        let mut doc = Document {
            data,
            xref,
            trailer: Dict::new(),
            style: XrefStyle::Table,
            startxref: 0,
            size: 0,
            objstms: RefCell::new(HashMap::new()),
            active_objstms: RefCell::new(HashSet::new()),
            inflate_scratch: RefCell::new(None),
            security: None,
        };
        if doc.read_xref_chain().is_err() || doc.trailer.get(b"Root").is_none() || !doc.root_ok() {
            doc.repair()?;
        }
        if let Some(enc) = doc.trailer.get(b"Encrypt").cloned() {
            let (dict, dict_id) = match &enc {
                Object::Ref(r) => (doc.get(*r).and_then(|o| o.as_dict().cloned()), Some(r.0)),
                Object::Dict(d) => (Some(d.clone()), None),
                _ => (None, None),
            };
            let id0 = match doc
                .trailer
                .get(b"ID")
                .and_then(Object::as_array)
                .and_then(|a| a.first())
            {
                Some(Object::Str(s)) => s.clone(),
                _ => Vec::new(),
            };
            doc.security = Some(crate::crypt::Security::new(
                &dict.ok_or(Error::Encrypted)?,
                &id0,
                dict_id,
            )?);
            // Object streams read before the key was known hold encrypted bytes.
            doc.objstms.borrow_mut().clear();
        }
        let max = doc.xref.max_key().unwrap_or(0).saturating_add(1);
        let declared = doc
            .trailer
            .get(b"Size")
            .and_then(Object::as_int)
            .unwrap_or(0)
            .clamp(0, u32::MAX as i64) as u32;
        doc.size = declared.max(max);
        Ok(doc)
    }

    fn decode_stream(&self, s: &Stream) -> Result<Vec<u8>, Error> {
        let mut scratch = self
            .inflate_scratch
            .borrow_mut()
            .take()
            .unwrap_or_else(filters::InflateScratch::new);
        let res = filters::decode_with_scratch(s, &mut scratch);
        *self.inflate_scratch.borrow_mut() = Some(scratch);
        res
    }

    fn root_ok(&self) -> bool {
        self.trailer
            .get(b"Root")
            .and_then(Object::as_ref)
            .and_then(|r| self.get(r))
            .and_then(|o| o.as_dict().cloned())
            .is_some()
    }

    fn read_xref_chain(&mut self) -> Result<(), Error> {
        let tail = self.data.len().saturating_sub(2048);
        let at = rfind(&self.data[tail..], b"startxref").ok_or(Error::Malformed("no startxref"))?
            + tail;
        let mut p = Parser::new(&self.data, at + 9);
        let start = p
            .uint()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(Error::Malformed("bad startxref"))?;
        self.startxref = start;
        let mut next = Some(start);
        let mut seen = HashSet::new();
        let mut first = true;
        while let Some(off) = next.take() {
            if seen.len() >= 1024 || !seen.insert(off) || off >= self.data.len() {
                break;
            }
            let (entries, trailer, is_stream) = self.read_section(off, true)?;
            if first {
                self.style = if is_stream {
                    XrefStyle::Stream
                } else {
                    XrefStyle::Table
                };
                self.trailer = trailer.clone();
                first = false;
            }
            // Reverse insertion preserves last-entry-wins within a single section while
            // newer sections in the chain still take precedence over older `/Prev` sections.
            for (k, v) in entries.into_iter().rev() {
                self.xref.insert_if_absent(k, v);
            }
            next = trailer
                .get(b"Prev")
                .and_then(Object::as_int)
                .and_then(|v| usize::try_from(v).ok());
        }
        Ok(())
    }

    /// Reads one section (table, possibly hybrid, or stream) at `off`.
    fn read_section(
        &self,
        off: usize,
        allow_xref_stm: bool,
    ) -> Result<(Vec<(u32, Entry)>, Dict, bool), Error> {
        let mut p = Parser::new(&self.data, off);
        if p.expect_word(b"xref") {
            let mut entries = Vec::new();
            loop {
                let save = p.pos;
                let (Some(first), Some(count)) = (p.uint(), p.uint()) else {
                    p.pos = save;
                    break;
                };
                let avail_est = self.data.len().saturating_sub(p.pos) / 18;
                entries.reserve(usize::try_from(count).unwrap_or(usize::MAX).min(avail_est).min(65536));
                for i in 0..count {
                    p.skip_ws();
                    let end = p.pos.checked_add(18).ok_or(Error::Malformed("short xref"))?;
                    let line = self
                        .data
                        .get(p.pos..end)
                        .ok_or(Error::Malformed("short xref"))?;
                    let (Some(o), Some(g)) =
                        (parse_trimmed_u64(&line[0..10]), parse_trimmed_u64(&line[11..16]))
                    else {
                        return Err(Error::Malformed("bad xref entry"));
                    };
                    let kind = line[17];
                    let id = first
                        .checked_add(i)
                        .and_then(|v| u32::try_from(v).ok())
                        .ok_or(Error::Malformed("bad xref object id"))?;
                    let e = if kind == b'n' {
                        let offset =
                            usize::try_from(o).map_err(|_| Error::Malformed("bad xref entry"))?;
                        Entry::Offset(offset, g as u16)
                    } else {
                        Entry::Free
                    };
                    // Object 0 and offset 0 entries are free in practice.
                    let e = if id == 0 || (kind == b'n' && o == 0) {
                        Entry::Free
                    } else {
                        e
                    };
                    entries.push((id, e));
                    p.pos = end;
                }
            }
            if !p.expect_word(b"trailer") {
                return Err(Error::Malformed("no trailer"));
            }
            let Some(Object::Dict(trailer)) = p.object(&|_| None, 0) else {
                return Err(Error::Malformed("bad trailer"));
            };
            if allow_xref_stm {
                if let Some(stm) = trailer
                    .get(b"XRefStm")
                    .and_then(Object::as_int)
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&o| o < self.data.len())
                {
                    if let Ok((more, _, true)) = self.read_section(stm, false) {
                        let mut merged: BTreeMap<u32, Entry> = entries.into_iter().collect();
                        for (k, v) in more {
                            match merged.get(&k) {
                                Some(Entry::Free) | None => {
                                    merged.insert(k, v);
                                }
                                _ => {}
                            }
                        }
                        entries = merged.into_iter().collect();
                    }
                }
            }
            return Ok((entries, trailer, false));
        }
        let len = |r: ObjId| self.length_hint(r);
        let mut p = Parser::new(&self.data, off);
        let Some((_, Object::Stream(s))) = p.indirect(&len) else {
            return Err(Error::Malformed("bad xref offset"));
        };
        if s.dict.get(b"Type").and_then(Object::as_name) != Some(b"XRef") {
            return Err(Error::Malformed("not an xref stream"));
        }
        let data = self.decode_stream(&s)?;
        let w_arr = s
            .dict
            .get(b"W")
            .and_then(Object::as_array)
            .ok_or(Error::Malformed("no /W"))?;
        let mut w = Vec::with_capacity(w_arr.len());
        for o in w_arr {
            let v = o
                .as_int()
                .and_then(|x| usize::try_from(x).ok())
                .ok_or(Error::Malformed("bad /W"))?;
            w.push(v);
        }
        if w.len() < 3 || w[..3].iter().any(|&x| x > 8) {
            return Err(Error::Malformed("bad /W"));
        }
        let (w0, w1, w2) = (w[0], w[1], w[2]);
        let row = w0 + w1 + w2;
        if row == 0 {
            return Err(Error::Malformed("bad /W"));
        }
        let size = s.dict.get(b"Size").and_then(Object::as_int).unwrap_or(0);
        let index: Vec<i64> = match s.dict.get(b"Index").and_then(Object::as_array) {
            Some(a) => a.iter().filter_map(Object::as_int).collect(),
            None => vec![0, size],
        };
        let max_rows = data.len() / row;
        let mut entries = Vec::with_capacity(max_rows.min(65536));
        let mut pos = 0usize;
        for pair in index.chunks(2) {
            let (Some(first), Some(count)) = (
                u32::try_from(pair[0]).ok(),
                pair.get(1).copied().and_then(|c| u32::try_from(c).ok()),
            ) else {
                return Err(Error::Malformed("bad /Index"));
            };
            let available = data.len().saturating_sub(pos) / row;
            let take = (count as usize).min(available);
            if (w0, w1, w2) == (1, 4, 2) {
                let slice = &data[pos..pos + take * 7];
                for (i, r) in slice.chunks_exact(7).enumerate() {
                    pos += 7;
                    let e = match r[0] {
                        0 => Entry::Free,
                        1 => Entry::Offset(
                            u32::from_be_bytes([r[1], r[2], r[3], r[4]]) as usize,
                            u16::from_be_bytes([r[5], r[6]]),
                        ),
                        2 => Entry::Compressed(
                            u32::from_be_bytes([r[1], r[2], r[3], r[4]]),
                            u16::from_be_bytes([r[5], r[6]]) as u32,
                        ),
                        _ => continue,
                    };
                    let Some(id) = first.checked_add(i as u32) else {
                        break;
                    };
                    entries.push((id, e));
                }
            } else {
                for i in 0..take {
                    let end = pos
                        .checked_add(row)
                        .ok_or(Error::Malformed("short xref stream"))?;
                    let Some(r) = data.get(pos..end) else { break };
                    pos = end;
                    let kind = if w0 == 0 { 1 } else { read_be(&r[..w0]) };
                    let f2 = read_be(&r[w0..w0 + w1]);
                    let f3 = read_be(&r[w0 + w1..]);
                    let e = match kind {
                        0 => Entry::Free,
                        1 => Entry::Offset(f2 as usize, f3 as u16),
                        2 => Entry::Compressed(f2 as u32, f3 as u32),
                        _ => continue,
                    };
                    let Some(id) = first.checked_add(i as u32) else {
                        break;
                    };
                    entries.push((id, e));
                }
            }
        }
        Ok((entries, s.dict, true))
    }

    /// Resolves an indirect `/Length` (only plain integers stored uncompressed or in streams).
    fn length_hint(&self, r: ObjId) -> Option<i64> {
        match self.xref.get(r.0)? {
            Entry::Offset(off, _) => {
                let mut p = Parser::new(&self.data, *off);
                p.uint()?;
                p.uint()?;
                if !p.expect_word(b"obj") {
                    return None;
                }
                p.uint().map(|v| v as i64)
            }
            Entry::Compressed(..) => self.get(r)?.as_int(),
            Entry::Free => None,
        }
    }

    /// Loads an object from the file.
    pub fn get(&self, id: ObjId) -> Option<Object> {
        match *self.xref.get(id.0)? {
            Entry::Free => None,
            Entry::Offset(off, _) => {
                let len = |r: ObjId| self.length_hint(r);
                let mut p = Parser::new(&self.data, off);
                let (got, mut obj) = p.indirect(&len)?;
                if got.0 != id.0 {
                    return None;
                }
                if let Some(sec) = &self.security {
                    sec.crypt(got, &mut obj, false);
                }
                Some(obj)
            }
            Entry::Compressed(stm, idx) => {
                let os = self.objstm(stm)?;
                let &(_num, rel) = os
                    .offsets
                    .get(idx as usize)
                    .filter(|(n, _)| *n == id.0)
                    .or_else(|| os.offsets.iter().find(|(n, _)| *n == id.0))?;
                let pos = os.first.checked_add(rel).filter(|&p| p < os.data.len())?;
                let mut p = Parser::new(&os.data, pos);
                p.object(&|_| None, 0)
            }
        }
    }

    pub fn generation(&self, num: u32) -> u16 {
        match self.xref.get(num) {
            Some(Entry::Offset(_, g)) => *g,
            _ => 0,
        }
    }

    fn objstm(&self, num: u32) -> Option<Rc<ObjStm>> {
        if let Some(o) = self.objstms.borrow().get(&num) {
            return Some(o.clone());
        }
        if !self.active_objstms.borrow_mut().insert(num) {
            return None;
        }
        let _guard = ActiveObjStmGuard {
            set: &self.active_objstms,
            num,
        };
        let Entry::Offset(..) = self.xref.get(num)? else {
            return None;
        };
        let Object::Stream(s) = self.get(ObjId(num, 0))? else {
            return None;
        };
        let data = self.decode_stream(&s).ok()?;
        let n = usize::try_from(s.dict.get(b"N").and_then(Object::as_int)?).ok()?;
        let first = usize::try_from(s.dict.get(b"First").and_then(Object::as_int)?).ok()?;
        if first > data.len() {
            return None;
        }
        let mut p = Parser::new(&data[..first], 0);
        // Each `obj_num offset` header pair needs at least 3 bytes (e.g. `1 0`), so cap
        // preallocation from untrusted `/N` against the actual header slice.
        let cap = n.min(first / 3).min(65536);
        let mut offsets = Vec::with_capacity(cap);
        for _ in 0..n {
            let (Some(o), Some(r)) = (p.uint(), p.uint()) else {
                break;
            };
            let (Ok(o), Ok(r)) = (u32::try_from(o), usize::try_from(r)) else {
                break;
            };
            offsets.push((o, r));
        }
        let os = Rc::new(ObjStm {
            data,
            first,
            offsets,
        });
        self.objstms.borrow_mut().insert(num, os.clone());
        Some(os)
    }

    /// Rebuilds the cross-reference map by scanning for `n g obj`.
    fn repair(&mut self) -> Result<(), Error> {
        self.style = XrefStyle::Repaired;
        self.xref.clear();
        self.objstms.borrow_mut().clear();
        let data = &self.data;
        let mut found: Vec<(u32, u16, usize)> = Vec::new();
        let mut i = 0;
        while let Some(rel) = find(&data[i..], b"obj") {
            let at = i + rel;
            i = at + 3;
            if at >= 3 && &data[at - 3..at] == b"end" {
                continue;
            }
            if data
                .get(at + 3)
                .is_some_and(|&b| !is_white(b) && !crate::parse::is_delim(b))
            {
                continue;
            }
            // Walk back over `num ws gen ws`.
            let mut j = at;
            let back_ws = |j: &mut usize| {
                let s = *j;
                while *j > 0 && is_white(data[*j - 1]) {
                    *j -= 1;
                }
                s != *j
            };
            let back_num = |j: &mut usize| -> Option<u64> {
                let e = *j;
                while *j > 0 && data[*j - 1].is_ascii_digit() {
                    *j -= 1;
                }
                if *j == e {
                    return None;
                }
                let mut acc = 0u64;
                for &b in &data[*j..e] {
                    acc = acc.checked_mul(10)?.checked_add((b - b'0') as u64)?;
                }
                Some(acc)
            };
            if !back_ws(&mut j) {
                continue;
            }
            let Some(gen) = back_num(&mut j) else {
                continue;
            };
            if !back_ws(&mut j) {
                continue;
            }
            let Some(num) = back_num(&mut j) else {
                continue;
            };
            if j > 0 && !is_white(data[j - 1]) && !crate::parse::is_delim(data[j - 1]) {
                continue;
            }
            if num == 0 || num > u32::MAX as u64 {
                continue;
            }
            found.push((num as u32, gen as u16, j));
        }
        for (num, gen, off) in found {
            self.xref.insert(num, Entry::Offset(off, gen));
        }
        // Objects inside object streams.
        let ids = self.xref.keys();
        let mut trailer: Option<Dict> = None;
        for num in ids {
            if let Some(Object::Stream(s)) = self.get(ObjId(num, 0)) {
                match s.dict.get(b"Type").and_then(Object::as_name) {
                    Some(b"ObjStm") => {
                        if let Some(os) = self.objstm(num) {
                            for (k, (n, _)) in os.offsets.iter().enumerate() {
                                self.xref
                                    .insert_if_absent(*n, Entry::Compressed(num, k as u32));
                            }
                        }
                    }
                    Some(b"XRef") if s.dict.get(b"Root").is_some() => {
                        trailer = Some(s.dict.clone())
                    }
                    _ => {}
                }
            }
        }
        // The last `trailer` dictionary with a /Root wins over xref streams.
        let mut at = 0;
        while let Some(rel) = find(&self.data[at..], b"trailer") {
            let mut p = Parser::new(&self.data, at + rel + 7);
            if let Some(Object::Dict(d)) = p.object(&|_| None, 0) {
                if d.get(b"Root").is_some() {
                    trailer = Some(d);
                }
            }
            at += rel + 7;
        }
        let mut trailer = trailer.unwrap_or_default();
        for k in [
            &b"Prev"[..],
            b"XRefStm",
            b"Type",
            b"W",
            b"Index",
            b"Length",
            b"Filter",
            b"DecodeParms",
        ] {
            trailer.remove(k);
        }
        if !self.root_ok_in(&trailer) {
            let catalog = self.xref.keys().into_iter().find(|&n| {
                self.get(ObjId(n, 0))
                    .and_then(|o| {
                        o.as_dict()
                            .and_then(|d| d.get(b"Type"))
                            .and_then(Object::as_name)
                            .map(|t| t == b"Catalog")
                    })
                    .unwrap_or(false)
            });
            match catalog {
                Some(n) => trailer.set(b"Root", ObjId(n, self.generation(n))),
                None => return Err(Error::Malformed("no document catalog")),
            }
        }
        self.trailer = trailer;
        // A repaired file has no trustworthy previous section.
        self.startxref = 0;
        Ok(())
    }

    fn root_ok_in(&self, trailer: &Dict) -> bool {
        trailer
            .get(b"Root")
            .and_then(Object::as_ref)
            .and_then(|r| self.get(r))
            .is_some_and(|o| o.as_dict().is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn xref_table_parity_and_bench() {
        let mut tbl = XrefTable::new(100_000);
        let mut btree = BTreeMap::new();
        for i in 1u32..=2000 {
            let e = Entry::Offset(i as usize * 32, 0);
            tbl.insert(i, e);
            btree.insert(i, e);
        }
        // Sparse huge object id beyond dense_cap.
        tbl.insert(999_999_999, Entry::Offset(12345, 2));
        btree.insert(999_999_999, Entry::Offset(12345, 2));
        // insert_if_absent must not overwrite existing entries.
        tbl.insert_if_absent(5, Entry::Free);
        assert_eq!(tbl.get(5), Some(&Entry::Offset(160, 0)));
        assert_eq!(tbl.get(999_999_999), Some(&Entry::Offset(12345, 2)));
        assert_eq!(tbl.max_key(), Some(999_999_999));

        let iters = if cfg!(debug_assertions) { 10 } else { 2000 };
        let t0 = Instant::now();
        let mut sb = 0usize;
        for _ in 0..iters {
            for id in 1u32..=2000 {
                if let Some(Entry::Offset(o, _)) = black_box(&btree).get(&id) {
                    sb = sb.wrapping_add(*o);
                }
            }
        }
        let dt_b = t0.elapsed();

        let t1 = Instant::now();
        let mut sa = 0usize;
        for _ in 0..iters {
            for id in 1u32..=2000 {
                if let Some(Entry::Offset(o, _)) = black_box(&tbl).get(id) {
                    sa = sa.wrapping_add(*o);
                }
            }
        }
        let dt_a = t1.elapsed();
        assert_eq!(sa, sb);
        eprintln!(
            "[doc::XrefTable 2000 lookups x {iters}] BTreeMap={dt_b:?} -> Indexed={dt_a:?} ({:.2}x)",
            dt_b.as_secs_f64() / dt_a.as_secs_f64().max(1e-12)
        );
    }
}
