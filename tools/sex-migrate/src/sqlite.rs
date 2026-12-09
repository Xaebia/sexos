// SPDX-License-Identifier: GPL-3.0-only
//! Pure-Rust, zero-dependency, strictly read-only SQLite3 B-tree + overflow-page reader.
//!
//! Used to extract Homarr `/opt/homarr/db/db.sqlite` tables (`board`, `media`,
//! `app`, `item`, `search_engine`, `integration`) in `--root`, `--snapshot`, and offline
//! CI/test modes without requiring external `sqlite3` binaries or Cargo crates.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\0";

#[derive(Clone, Debug, PartialEq)]
pub enum SqliteValue {
    Null,
    Integer(i64),
    Float(f64),
    Blob(Vec<u8>),
    Text(String),
}

impl SqliteValue {
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Self::Integer(i) => Some(*i),
            _ => None,
        }
    }

    pub fn as_blob(&self) -> Option<&[u8]> {
        match self {
            Self::Blob(b) => Some(b.as_slice()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SqliteTableRow {
    pub rowid: i64,
    cols: BTreeMap<String, SqliteValue>,
}

impl SqliteTableRow {
    pub fn get(&self, col: &str) -> Option<&SqliteValue> {
        self.cols.get(&col.to_ascii_lowercase())
    }

    pub fn get_text(&self, col: &str) -> Option<String> {
        self.get(col).and_then(|v| v.as_text().map(str::to_string))
    }

    pub fn get_int(&self, col: &str) -> Option<i64> {
        self.get(col).and_then(|v| v.as_int())
    }

    pub fn get_blob(&self, col: &str) -> Option<&[u8]> {
        self.get(col).and_then(|v| v.as_blob())
    }
}

#[derive(Clone, Debug)]
struct TableSchema {
    root_page: u32,
    columns: Vec<(String, bool)>, // (lowercase_name, is_integer_pk)
}

/// Strictly read-only in-memory SQLite3 database reader.
pub struct SqliteDb {
    bytes: Vec<u8>,
    page_size: usize,
    usable_size: usize,
    tables: BTreeMap<String, TableSchema>,
}

impl SqliteDb {
    pub fn open(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("read sqlite {}: {e}", path.display()))?;
        Self::from_bytes(bytes)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        if bytes.len() < 100 || &bytes[0..16] != SQLITE_MAGIC {
            return Err("not a valid SQLite3 database file".into());
        }
        let raw_ps = u16::from_be_bytes([bytes[16], bytes[17]]) as usize;
        let page_size = if raw_ps == 1 { 65_536 } else { raw_ps };
        if page_size < 512 || !page_size.is_power_of_two() || bytes.len() < page_size {
            return Err(format!("invalid SQLite page size {page_size}"));
        }
        let reserved = bytes[20] as usize;
        if reserved >= page_size || page_size - reserved < 480 {
            return Err(format!("invalid SQLite reserved byte count {reserved}"));
        }
        let usable_size = page_size - reserved;

        let mut db = Self {
            bytes,
            page_size,
            usable_size,
            tables: BTreeMap::new(),
        };
        db.load_schema()?;
        Ok(db)
    }

    pub fn table_names(&self) -> Vec<String> {
        self.tables.keys().cloned().collect()
    }

    pub fn has_table(&self, name: &str) -> bool {
        self.tables.contains_key(&name.to_ascii_lowercase())
    }

    pub fn read_table(&self, name: &str) -> Result<Vec<SqliteTableRow>, String> {
        let key = name.to_ascii_lowercase();
        let schema = self
            .tables
            .get(&key)
            .ok_or_else(|| format!("table {name:?} not found in sqlite_schema"))?;
        if schema.root_page == 0 {
            return Ok(Vec::new());
        }
        let mut raw_rows = Vec::new();
        let mut visited = BTreeSet::new();
        self.walk_table_btree(schema.root_page, &mut visited, &mut raw_rows)?;

        let mut rows = Vec::with_capacity(raw_rows.len());
        for (rowid, values) in raw_rows {
            let mut cols = BTreeMap::new();
            for (idx, (col_name, is_int_pk)) in schema.columns.iter().enumerate() {
                let val = values.get(idx).cloned().unwrap_or(SqliteValue::Null);
                let resolved = if *is_int_pk && matches!(val, SqliteValue::Null) {
                    SqliteValue::Integer(rowid)
                } else {
                    val
                };
                cols.insert(col_name.clone(), resolved);
            }
            rows.push(SqliteTableRow { rowid, cols });
        }
        Ok(rows)
    }

    fn load_schema(&mut self) -> Result<(), String> {
        let mut raw_rows = Vec::new();
        let mut visited = BTreeSet::new();
        self.walk_table_btree(1, &mut visited, &mut raw_rows)?;

        for (_, vals) in raw_rows {
            // sqlite_schema: (type, name, tbl_name, rootpage, sql)
            let kind = vals.first().and_then(SqliteValue::as_text).unwrap_or("");
            if kind != "table" {
                continue;
            }
            let Some(tbl_name) = vals.get(2).and_then(SqliteValue::as_text) else {
                continue;
            };
            let root_page = vals.get(3).and_then(SqliteValue::as_int).unwrap_or(0);
            let sql = vals.get(4).and_then(SqliteValue::as_text).unwrap_or("");
            if root_page <= 0 {
                continue;
            }
            let columns = parse_create_table_columns(sql);
            self.tables.insert(
                tbl_name.to_ascii_lowercase(),
                TableSchema {
                    root_page: root_page as u32,
                    columns,
                },
            );
        }
        Ok(())
    }

    fn page(&self, page_no: u32) -> Result<&[u8], String> {
        if page_no == 0 {
            return Err("invalid page number 0".into());
        }
        let start = (page_no as usize - 1) * self.page_size;
        let end = start + self.page_size;
        if end > self.bytes.len() {
            return Err(format!("page {page_no} out of bounds"));
        }
        Ok(&self.bytes[start..end])
    }

    fn walk_table_btree(
        &self,
        page_no: u32,
        visited: &mut BTreeSet<u32>,
        out: &mut Vec<(i64, Vec<SqliteValue>)>,
    ) -> Result<(), String> {
        if !visited.insert(page_no) {
            return Err(format!("cycle detected in SQLite B-tree at page {page_no}"));
        }
        let page = self.page(page_no)?;
        let hdr_off = if page_no == 1 { 100usize } else { 0usize };
        if hdr_off + 8 > page.len() {
            return Err(format!("truncated B-tree header on page {page_no}"));
        }
        let page_type = page[hdr_off];
        let cell_count = u16::from_be_bytes([page[hdr_off + 3], page[hdr_off + 4]]) as usize;

        match page_type {
            0x05 => {
                // Interior table B-tree page
                if hdr_off + 12 > page.len() {
                    return Err(format!("truncated interior header on page {page_no}"));
                }
                let right_most = u32::from_be_bytes([
                    page[hdr_off + 8],
                    page[hdr_off + 9],
                    page[hdr_off + 10],
                    page[hdr_off + 11],
                ]);
                let ptr_base = hdr_off + 12;
                if ptr_base + cell_count * 2 > page.len() {
                    return Err(format!("cell pointer array overflow on page {page_no}"));
                }
                let mut children = Vec::with_capacity(cell_count + 1);
                for i in 0..cell_count {
                    let p_off = ptr_base + i * 2;
                    let cell_off = u16::from_be_bytes([page[p_off], page[p_off + 1]]) as usize;
                    if cell_off + 4 > page.len() {
                        return Err(format!("interior cell out of bounds on page {page_no}"));
                    }
                    let child = u32::from_be_bytes([
                        page[cell_off],
                        page[cell_off + 1],
                        page[cell_off + 2],
                        page[cell_off + 3],
                    ]);
                    children.push(child);
                }
                children.push(right_most);
                for child in children {
                    self.walk_table_btree(child, visited, out)?;
                }
            }
            0x0d => {
                // Leaf table B-tree page
                let ptr_base = hdr_off + 8;
                if ptr_base + cell_count * 2 > page.len() {
                    return Err(format!("cell pointer array overflow on page {page_no}"));
                }
                for i in 0..cell_count {
                    let p_off = ptr_base + i * 2;
                    let cell_off = u16::from_be_bytes([page[p_off], page[p_off + 1]]) as usize;
                    if cell_off >= page.len() {
                        return Err(format!("leaf cell out of bounds on page {page_no}"));
                    }
                    let (payload_len_i, n1) = read_varint(&page[cell_off..])?;
                    if payload_len_i < 0 {
                        return Err("negative payload length".into());
                    }
                    let payload_len = payload_len_i as usize;
                    if cell_off + n1 > page.len() {
                        return Err(format!("leaf cell rowid out of bounds on page {page_no}"));
                    }
                    let (rowid, n2) = read_varint(&page[cell_off + n1..])?;
                    let payload_start = cell_off + n1 + n2;
                    let payload = self.read_table_payload(page, payload_start, payload_len)?;
                    let values = decode_record(&payload)?;
                    out.push((rowid, values));
                }
            }
            other => {
                return Err(format!(
                    "unexpected B-tree page type 0x{other:02x} on page {page_no}"
                ));
            }
        }
        Ok(())
    }

    fn read_table_payload(
        &self,
        page: &[u8],
        payload_start: usize,
        payload_len: usize,
    ) -> Result<Vec<u8>, String> {
        let u = self.usable_size;
        let x = u - 35;
        if payload_len <= x {
            let end = payload_start + payload_len;
            if end > page.len() {
                return Err("inline SQLite payload exceeds page boundary".into());
            }
            return Ok(page[payload_start..end].to_vec());
        }

        if payload_len > self.bytes.len() {
            return Err(format!(
                "SQLite cell payload length {payload_len} exceeds database size {}",
                self.bytes.len()
            ));
        }

        let m = ((u - 12) * 32 / 255) - 23;
        let k = m + ((payload_len - m) % (u - 4));
        let inline_len = if k <= x { k } else { m };
        if payload_start + inline_len + 4 > page.len() {
            return Err("overflow SQLite cell header exceeds page boundary".into());
        }

        let mut buf = Vec::with_capacity(payload_len.min(self.bytes.len()).min(1024 * 1024));
        buf.extend_from_slice(&page[payload_start..payload_start + inline_len]);
        let mut next_page = u32::from_be_bytes([
            page[payload_start + inline_len],
            page[payload_start + inline_len + 1],
            page[payload_start + inline_len + 2],
            page[payload_start + inline_len + 3],
        ]);

        let mut seen_overflow = BTreeSet::new();
        while buf.len() < payload_len {
            if next_page == 0 {
                return Err("truncated SQLite overflow chain".into());
            }
            if !seen_overflow.insert(next_page) {
                return Err(format!("cycle in SQLite overflow chain at page {next_page}"));
            }
            let ov_page = self.page(next_page)?;
            let next = u32::from_be_bytes([ov_page[0], ov_page[1], ov_page[2], ov_page[3]]);
            let remaining = payload_len - buf.len();
            let chunk = remaining.min(u - 4);
            buf.extend_from_slice(&ov_page[4..4 + chunk]);
            next_page = next;
        }

        Ok(buf)
    }
}

fn read_varint(buf: &[u8]) -> Result<(i64, usize), String> {
    if buf.is_empty() {
        return Err("unexpected EOF reading SQLite varint".into());
    }
    let mut val: u64 = 0;
    for i in 0..8 {
        let Some(&b) = buf.get(i) else {
            return Err("truncated SQLite varint".into());
        };
        val = (val << 7) | ((b & 0x7f) as u64);
        if b & 0x80 == 0 {
            return Ok((val as i64, i + 1));
        }
    }
    let Some(&b8) = buf.get(8) else {
        return Err("truncated 9-byte SQLite varint".into());
    };
    val = (val << 8) | (b8 as u64);
    Ok((val as i64, 9))
}

fn decode_record(payload: &[u8]) -> Result<Vec<SqliteValue>, String> {
    let (hdr_len_i, hdr_var_len) = read_varint(payload)?;
    if hdr_len_i < 0 {
        return Err("negative SQLite record header length".into());
    }
    let hdr_len = hdr_len_i as usize;
    if hdr_len < hdr_var_len || hdr_len > payload.len() {
        return Err(format!("invalid SQLite record header length {hdr_len}"));
    }

    let mut serial_types = Vec::new();
    let mut h_off = hdr_var_len;
    while h_off < hdr_len {
        let (st, n) = read_varint(&payload[h_off..hdr_len])?;
        if st < 0 {
            return Err("negative SQLite serial type".into());
        }
        serial_types.push(st as u64);
        h_off += n;
    }

    let mut d_off = hdr_len;
    let mut values = Vec::with_capacity(serial_types.len());
    for st in serial_types {
        let v = match st {
            0 => SqliteValue::Null,
            1 => {
                let b = *payload.get(d_off).ok_or("record EOF (i8)")? as i8;
                d_off += 1;
                SqliteValue::Integer(b as i64)
            }
            2 => {
                let s = payload.get(d_off..d_off + 2).ok_or("record EOF (i16)")?;
                d_off += 2;
                SqliteValue::Integer(i16::from_be_bytes([s[0], s[1]]) as i64)
            }
            3 => {
                let s = payload.get(d_off..d_off + 3).ok_or("record EOF (i24)")?;
                d_off += 3;
                let sign = if s[0] & 0x80 != 0 { 0xff } else { 0x00 };
                let val = i32::from_be_bytes([sign, s[0], s[1], s[2]]) as i64;
                SqliteValue::Integer(val)
            }
            4 => {
                let s = payload.get(d_off..d_off + 4).ok_or("record EOF (i32)")?;
                d_off += 4;
                SqliteValue::Integer(i32::from_be_bytes([s[0], s[1], s[2], s[3]]) as i64)
            }
            5 => {
                let s = payload.get(d_off..d_off + 6).ok_or("record EOF (i48)")?;
                d_off += 6;
                let sign = if s[0] & 0x80 != 0 { 0xff } else { 0x00 };
                let val = i64::from_be_bytes([sign, sign, s[0], s[1], s[2], s[3], s[4], s[5]]);
                SqliteValue::Integer(val)
            }
            6 => {
                let s = payload.get(d_off..d_off + 8).ok_or("record EOF (i64)")?;
                d_off += 8;
                SqliteValue::Integer(i64::from_be_bytes([
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                ]))
            }
            7 => {
                let s = payload.get(d_off..d_off + 8).ok_or("record EOF (f64)")?;
                d_off += 8;
                SqliteValue::Float(f64::from_be_bytes([
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                ]))
            }
            8 => SqliteValue::Integer(0),
            9 => SqliteValue::Integer(1),
            10 | 11 => SqliteValue::Null,
            n if n >= 12 && n % 2 == 0 => {
                let len = ((n - 12) / 2) as usize;
                let s = payload.get(d_off..d_off + len).ok_or("record EOF (blob)")?;
                d_off += len;
                SqliteValue::Blob(s.to_vec())
            }
            n => {
                let len = ((n - 13) / 2) as usize;
                let s = payload.get(d_off..d_off + len).ok_or("record EOF (text)")?;
                d_off += len;
                SqliteValue::Text(String::from_utf8_lossy(s).into_owned())
            }
        };
        values.push(v);
    }

    Ok(values)
}

fn parse_create_table_columns(sql: &str) -> Vec<(String, bool)> {
    let Some(open_idx) = sql.find('(') else {
        return Vec::new();
    };
    let Some(close_idx) = sql.rfind(')') else {
        return Vec::new();
    };
    if close_idx <= open_idx {
        return Vec::new();
    }
    let body = &sql[open_idx + 1..close_idx];
    let mut defs = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut quote: Option<char> = None;

    for (idx, ch) in body.char_indices() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' | '`' => quote = Some(ch),
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                defs.push(body[start..idx].trim());
                start = idx + 1;
            }
            _ => {}
        }
    }
    defs.push(body[start..].trim());

    let mut cols = Vec::new();
    for def in defs {
        let t = def.trim();
        if t.is_empty() {
            continue;
        }
        let norm = t
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_uppercase();
        if is_table_constraint(&norm) {
            continue;
        }
        let name = extract_sql_ident(t);
        if !name.is_empty() {
            let is_int_pk = norm.contains("INTEGER PRIMARY KEY");
            cols.push((name.to_ascii_lowercase(), is_int_pk));
        }
    }
    cols
}

fn starts_with_sql_keyword(upper_norm: &str, kw: &str) -> bool {
    let Some(rest) = upper_norm.strip_prefix(kw) else {
        return false;
    };
    rest.is_empty() || rest.starts_with(' ') || rest.starts_with('(')
}

fn is_table_constraint(upper_norm: &str) -> bool {
    starts_with_sql_keyword(upper_norm, "PRIMARY KEY")
        || starts_with_sql_keyword(upper_norm, "UNIQUE")
        || starts_with_sql_keyword(upper_norm, "CHECK")
        || starts_with_sql_keyword(upper_norm, "FOREIGN KEY")
        || starts_with_sql_keyword(upper_norm, "CONSTRAINT")
}

fn extract_sql_ident(def: &str) -> String {
    let t = def.trim_start();
    if let Some(first) = t.chars().next() {
        if matches!(first, '"' | '`' | '\'') {
            let end_char = first;
            if let Some(end) = t[1..].find(end_char) {
                return t[1..1 + end].to_string();
            }
        } else if first == '[' {
            if let Some(end) = t[1..].find(']') {
                return t[1..1 + end].to_string();
            }
        }
    }
    t.split_whitespace().next().unwrap_or("").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_varint(out: &mut Vec<u8>, v: u64) {
        if v <= 0x7f {
            out.push(v as u8);
            return;
        }
        let mut bytes = Vec::new();
        let mut n = v;
        while n > 0 {
            bytes.push((n & 0x7f) as u8);
            n >>= 7;
        }
        bytes.reverse();
        for (i, b) in bytes.iter().enumerate() {
            if i + 1 < bytes.len() {
                out.push(b | 0x80);
            } else {
                out.push(*b);
            }
        }
    }

    fn encode_record(values: &[SqliteValue]) -> Vec<u8> {
        let mut header = Vec::new();
        let mut body = Vec::new();
        for v in values {
            match v {
                SqliteValue::Null => push_varint(&mut header, 0),
                SqliteValue::Integer(0) => push_varint(&mut header, 8),
                SqliteValue::Integer(1) => push_varint(&mut header, 9),
                SqliteValue::Integer(i) => {
                    push_varint(&mut header, 6);
                    body.extend_from_slice(&i.to_be_bytes());
                }
                SqliteValue::Float(f) => {
                    push_varint(&mut header, 7);
                    body.extend_from_slice(&f.to_be_bytes());
                }
                SqliteValue::Blob(b) => {
                    push_varint(&mut header, (b.len() as u64) * 2 + 12);
                    body.extend_from_slice(b);
                }
                SqliteValue::Text(s) => {
                    push_varint(&mut header, (s.len() as u64) * 2 + 13);
                    body.extend_from_slice(s.as_bytes());
                }
            }
        }
        let hdr_len = if header.len() + 1 <= 0x7f {
            header.len() + 1
        } else {
            header.len() + 2
        };
        let mut out = Vec::new();
        push_varint(&mut out, hdr_len as u64);
        out.extend_from_slice(&header);
        out.extend_from_slice(&body);
        out
    }

    fn build_leaf_page(page: &mut [u8], hdr_off: usize, cells: &[(i64, Vec<u8>)]) {
        let mut cursor = page.len();
        let mut ptrs = Vec::with_capacity(cells.len());
        for (rowid, payload) in cells {
            let mut cell = Vec::new();
            push_varint(&mut cell, payload.len() as u64);
            push_varint(&mut cell, *rowid as u64);
            cell.extend_from_slice(payload);
            cursor -= cell.len();
            page[cursor..cursor + cell.len()].copy_from_slice(&cell);
            ptrs.push(cursor as u16);
        }
        page[hdr_off] = 0x0d;
        page[hdr_off + 3..hdr_off + 5].copy_from_slice(&(cells.len() as u16).to_be_bytes());
        page[hdr_off + 5..hdr_off + 7].copy_from_slice(&(cursor as u16).to_be_bytes());
        for (i, ptr) in ptrs.iter().enumerate() {
            let off = hdr_off + 8 + i * 2;
            page[off..off + 2].copy_from_slice(&ptr.to_be_bytes());
        }
    }

    #[test]
    fn reads_btree_interior_leaf_and_overflow_blob_chains() {
        // 4-page 512-byte SQLite3 database:
        // Page 1: sqlite_schema (board -> root 2, media -> root 3)
        // Page 2: board leaf page
        // Page 3: media leaf page with inline small row + overflowing 1100-byte blob
        // Page 4..6: overflow chain for the 1100-byte blob
        let ps = 512usize;
        let mut db = vec![0u8; ps * 6];
        db[0..16].copy_from_slice(SQLITE_MAGIC);
        db[16..18].copy_from_slice(&(ps as u16).to_be_bytes());
        db[18] = 1;
        db[19] = 1;

        let schema_board = encode_record(&[
            SqliteValue::Text("table".into()),
            SqliteValue::Text("board".into()),
            SqliteValue::Text("board".into()),
            SqliteValue::Integer(2),
            SqliteValue::Text("CREATE TABLE \"board\" (\"id\" text PRIMARY KEY, \"name\" text, \"custom_css\" text)".into()),
        ]);
        let schema_media = encode_record(&[
            SqliteValue::Text("table".into()),
            SqliteValue::Text("media".into()),
            SqliteValue::Text("media".into()),
            SqliteValue::Integer(3),
            SqliteValue::Text("CREATE TABLE `media` (`id` text PRIMARY KEY, `name` text, `content` blob, `size` integer)".into()),
        ]);
        build_leaf_page(&mut db[0..ps], 100, &[(1, schema_board), (2, schema_media)]);

        let board_row = encode_record(&[
            SqliteValue::Text("b1".into()),
            SqliteValue::Text("Xaebia".into()),
            SqliteValue::Text(".glass { backdrop-filter: blur(18px); }".into()),
        ]);
        build_leaf_page(&mut db[ps..ps * 2], 0, &[(1, board_row)]);

        // Large blob that overflows page size (1100 bytes > X=477 on 512B page)
        let big_blob: Vec<u8> = (0..1100).map(|i| ((i * 19 + 7) % 251) as u8).collect();
        let media_payload = encode_record(&[
            SqliteValue::Text("m1".into()),
            SqliteValue::Text("wallpaper.webp".into()),
            SqliteValue::Blob(big_blob.clone()),
            SqliteValue::Integer(big_blob.len() as i64),
        ]);
        // Compute inline length per SQLite spec (U=512, X=477, M=35, P=media_payload.len())
        let u = ps;
        let x = u - 35;
        let m = ((u - 12) * 32 / 255) - 23;
        let p = media_payload.len();
        let k = m + ((p - m) % (u - 4));
        let inline_len = if k <= x { k } else { m };
        assert!(p > x);

        let mut cell = Vec::new();
        push_varint(&mut cell, p as u64);
        push_varint(&mut cell, 1);
        cell.extend_from_slice(&media_payload[..inline_len]);
        cell.extend_from_slice(&4u32.to_be_bytes()); // first overflow page = 4
        let page3 = &mut db[ps * 2..ps * 3];
        let c_start = ps - cell.len();
        page3[c_start..ps].copy_from_slice(&cell);
        page3[0] = 0x0d;
        page3[3..5].copy_from_slice(&1u16.to_be_bytes());
        page3[5..7].copy_from_slice(&(c_start as u16).to_be_bytes());
        page3[8..10].copy_from_slice(&(c_start as u16).to_be_bytes());

        // Write overflow pages 4 -> 5 -> 6 -> 0
        let mut off = inline_len;
        for ov_idx in 0..3u32 {
            let page_no = 4 + ov_idx;
            let next = if off + (u - 4) < p { page_no + 1 } else { 0 };
            let start = (page_no as usize - 1) * ps;
            db[start..start + 4].copy_from_slice(&next.to_be_bytes());
            let chunk = (p - off).min(u - 4);
            db[start + 4..start + 4 + chunk].copy_from_slice(&media_payload[off..off + chunk]);
            off += chunk;
        }
        assert_eq!(off, p);

        let reader = SqliteDb::from_bytes(db).expect("parse sqlite");
        let boards = reader.read_table("board").expect("read board");
        assert_eq!(boards.len(), 1);
        assert_eq!(boards[0].get_text("name").as_deref(), Some("Xaebia"));
        assert_eq!(
            boards[0].get_text("custom_css").as_deref(),
            Some(".glass { backdrop-filter: blur(18px); }")
        );

        let media = reader.read_table("media").expect("read media");
        assert_eq!(media.len(), 1);
        assert_eq!(media[0].get_text("name").as_deref(), Some("wallpaper.webp"));
        assert_eq!(media[0].get_int("size"), Some(1100));
        assert_eq!(media[0].get_blob("content"), Some(big_blob.as_slice()));
    }

    #[test]
    fn reads_interior_btree_page_0x05_across_multiple_leaves() {
        // Page 1: sqlite_schema (items -> root 2)
        // Page 2: interior 0x05 -> left child page 3 (rowid <= 1), right_most page 4 (rowid > 1)
        // Page 3: leaf 0x0d with row 1
        // Page 4: leaf 0x0d with row 2
        let ps = 512usize;
        let mut db = vec![0u8; ps * 4];
        db[0..16].copy_from_slice(SQLITE_MAGIC);
        db[16..18].copy_from_slice(&(ps as u16).to_be_bytes());
        db[18] = 1;
        db[19] = 1;

        let s_items = encode_record(&[
            SqliteValue::Text("table".into()),
            SqliteValue::Text("item".into()),
            SqliteValue::Text("item".into()),
            SqliteValue::Integer(2),
            SqliteValue::Text("CREATE TABLE item (id text, kind text)".into()),
        ]);
        build_leaf_page(&mut db[0..ps], 100, &[(1, s_items)]);

        // Interior page 2
        let p2 = &mut db[ps..ps * 2];
        let mut icell = Vec::new();
        icell.extend_from_slice(&3u32.to_be_bytes()); // left_child = page 3
        push_varint(&mut icell, 1); // key rowid = 1
        let c_start = ps - icell.len();
        p2[c_start..ps].copy_from_slice(&icell);
        p2[0] = 0x05;
        p2[3..5].copy_from_slice(&1u16.to_be_bytes()); // 1 cell
        p2[5..7].copy_from_slice(&(c_start as u16).to_be_bytes());
        p2[8..12].copy_from_slice(&4u32.to_be_bytes()); // right_most = page 4
        p2[12..14].copy_from_slice(&(c_start as u16).to_be_bytes());

        let r1 = encode_record(&[SqliteValue::Text("i1".into()), SqliteValue::Text("clock".into())]);
        build_leaf_page(&mut db[ps * 2..ps * 3], 0, &[(1, r1)]);

        let r2 = encode_record(&[SqliteValue::Text("i2".into()), SqliteValue::Text("app".into())]);
        build_leaf_page(&mut db[ps * 3..ps * 4], 0, &[(2, r2)]);

        let reader = SqliteDb::from_bytes(db).expect("parse interior sqlite");
        let rows = reader.read_table("item").expect("read item");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].get_text("kind").as_deref(), Some("clock"));
        assert_eq!(rows[1].get_text("kind").as_deref(), Some("app"));
    }

    #[test]
    fn oob_leaf_cell_offset_returns_err_instead_of_panicking() {
        let ps = 4096usize;
        let mut db = vec![0u8; ps * 2];
        db[0..16].copy_from_slice(SQLITE_MAGIC);
        db[16..18].copy_from_slice(&(ps as u16).to_be_bytes());
        db[18] = 1;
        db[19] = 1;
        // Page 1 leaf (0x0d) with 1 cell whose pointer is 5000 (> 4096)
        db[100] = 0x0d;
        db[103..105].copy_from_slice(&1u16.to_be_bytes());
        db[108..110].copy_from_slice(&5000u16.to_be_bytes());

        let err = match SqliteDb::from_bytes(db) {
            Ok(_) => panic!("expected Err for OOB leaf cell offset"),
            Err(e) => e,
        };
        assert!(err.contains("out of bounds"), "unexpected error: {err}");
    }

    #[test]
    fn parse_create_table_columns_preserves_check_status_and_unique_id() {
        let sql = "CREATE TABLE audit (
            id INTEGER PRIMARY KEY,
            check_status TEXT NOT NULL,
            unique_id INTEGER,
            constraint_label TEXT,
            primary_key_ver INTEGER,
            UNIQUE(unique_id),
            CHECK(length(check_status) > 0),
            FOREIGN KEY (unique_id) REFERENCES other(id),
            CONSTRAINT pk_audit PRIMARY KEY (id)
        )";
        let cols = parse_create_table_columns(sql);
        let names: Vec<&str> = cols.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            vec!["id", "check_status", "unique_id", "constraint_label", "primary_key_ver"]
        );
        assert!(cols[0].1);
        assert!(!cols[1].1);
    }
}
