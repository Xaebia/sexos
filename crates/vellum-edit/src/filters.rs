//! Stream decoding: enough to read cross-reference and object streams.

use miniz_oxide::inflate::core::DecompressorOxide;

use crate::cos::{Dict, Object, Stream};
use crate::parse::HEX_VAL;
use crate::Error;

/// Maximum decoded stream size (64 MiB). Cross-reference and object streams are
/// typically kilobytes to a few megabytes; this stops zlib, ASCII85, and predictor
/// bombs well before multi-GiB OOM.
pub(crate) const MAX_DECODED_BYTES: usize = 64 * 1024 * 1024;

/// Maximum number of chained filters allowed in a `/Filter` array.
pub(crate) const MAX_FILTER_CHAIN: usize = 16;

/// Maximum `/Colors` components accepted in `/DecodeParms` (ISO 32000-1 allows >= 1;
/// DeviceN uses up to 32 in practice).
const MAX_COLORS: usize = 64;

/// Reusable Flate decompressor state (~38 KiB) so decoding multiple XRef/ObjStm
/// streams avoids allocating and zeroing a fresh `DecompressorOxide` each time.
pub(crate) struct InflateScratch {
    decomp: Box<DecompressorOxide>,
}

impl InflateScratch {
    pub(crate) fn new() -> Self {
        Self {
            decomp: Box::<DecompressorOxide>::default(),
        }
    }
}

/// Decodes a stream's data through its `/Filter` chain with the default output budget.
#[cfg(test)]
pub fn decode(stream: &Stream) -> Result<Vec<u8>, Error> {
    decode_with_limit(stream, MAX_DECODED_BYTES)
}

/// Decodes a stream's data reusing a caller-owned `InflateScratch`.
pub(crate) fn decode_with_scratch(
    stream: &Stream,
    scratch: &mut InflateScratch,
) -> Result<Vec<u8>, Error> {
    decode_impl(stream, MAX_DECODED_BYTES, Some(scratch))
}

#[cfg(test)]
pub(crate) fn decode_with_limit(stream: &Stream, max_bytes: usize) -> Result<Vec<u8>, Error> {
    decode_impl(stream, max_bytes, None)
}

fn decode_impl(
    stream: &Stream,
    max_bytes: usize,
    mut external_scratch: Option<&mut InflateScratch>,
) -> Result<Vec<u8>, Error> {
    let filters: Vec<&[u8]> = match stream.dict.get(b"Filter") {
        None => {
            if stream.data.len() > max_bytes {
                return Err(Error::Malformed("stream exceeds size limit"));
            }
            return Ok(stream.data.clone());
        }
        Some(Object::Name(n)) => vec![n.as_slice()],
        Some(Object::Array(a)) => {
            if a.len() > MAX_FILTER_CHAIN {
                return Err(Error::Malformed("too many stream filters"));
            }
            let mut out = Vec::with_capacity(a.len());
            for o in a {
                out.push(o.as_name().ok_or(Error::Malformed("bad /Filter"))?);
            }
            out
        }
        Some(_) => return Err(Error::Malformed("bad /Filter")),
    };
    let parms: Vec<Option<&Dict>> = match stream.dict.get(b"DecodeParms") {
        None | Some(Object::Null) => Vec::new(),
        Some(Object::Dict(d)) => vec![Some(d)],
        Some(Object::Array(a)) => {
            if a.len() > MAX_FILTER_CHAIN {
                return Err(Error::Malformed("too many /DecodeParms entries"));
            }
            a.iter().map(Object::as_dict).collect()
        }
        Some(_) => Vec::new(),
    };
    if filters.is_empty() {
        if stream.data.len() > max_bytes {
            return Err(Error::Malformed("stream exceeds size limit"));
        }
        return Ok(stream.data.clone());
    }
    let mut local_scratch: Option<InflateScratch> = None;
    let mut owned: Option<Vec<u8>> = None;
    for (i, f) in filters.iter().enumerate() {
        let parm = parms.get(i).copied().flatten();
        let src: &[u8] = owned.as_deref().unwrap_or(&stream.data);
        let next = match *f {
            b"FlateDecode" | b"Fl" => {
                let scratch: &mut InflateScratch = match external_scratch.as_deref_mut() {
                    Some(s) => s,
                    None => local_scratch.get_or_insert_with(InflateScratch::new),
                };
                predict(inflate(src, max_bytes, scratch)?, parm, max_bytes)?
            }
            b"ASCIIHexDecode" | b"AHx" => ascii_hex(src, max_bytes)?,
            b"ASCII85Decode" | b"A85" => ascii85(src, max_bytes)?,
            _ => return Err(Error::Unsupported("stream filter")),
        };
        owned = Some(next);
    }
    Ok(owned.unwrap_or_default())
}

enum InflateErr {
    LimitExceeded,
    BadData { produced_any: bool },
}

fn inflate(data: &[u8], max_bytes: usize, scratch: &mut InflateScratch) -> Result<Vec<u8>, Error> {
    match inflate_bounded(data, true, max_bytes, &mut scratch.decomp) {
        Ok(out) => Ok(out),
        Err(InflateErr::LimitExceeded) => {
            Err(Error::Malformed("decompressed stream exceeds size limit"))
        }
        Err(InflateErr::BadData {
            produced_any: false,
        }) => match inflate_bounded(data, false, max_bytes, &mut scratch.decomp) {
            Ok(out) => Ok(out),
            Err(InflateErr::LimitExceeded) => {
                Err(Error::Malformed("decompressed stream exceeds size limit"))
            }
            Err(InflateErr::BadData { .. }) => Err(Error::Malformed("bad deflate data")),
        },
        Err(InflateErr::BadData { produced_any: true }) => {
            Err(Error::Malformed("bad deflate data"))
        }
    }
}

fn inflate_bounded(
    mut input: &[u8],
    zlib_header: bool,
    max_bytes: usize,
    decomp: &mut DecompressorOxide,
) -> Result<Vec<u8>, InflateErr> {
    use miniz_oxide::inflate::core::{decompress, inflate_flags};
    use miniz_oxide::inflate::TINFLStatus;

    decomp.init();

    let mut flags = inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF;
    if zlib_header {
        flags |= inflate_flags::TINFL_FLAG_PARSE_ZLIB_HEADER;
    }

    // Allow up to `max_bytes + 1` in the scratch buffer so an exact `max_bytes` stream
    // reaches `Done` cleanly while `max_bytes + 1` triggers `LimitExceeded` immediately.
    let cap_limit = max_bytes.saturating_add(1);
    let initial = input
        .len()
        .saturating_mul(3)
        .clamp(512, 65536)
        .min(cap_limit)
        .max(1);
    let mut out = vec![0u8; initial];
    let mut out_pos = 0usize;

    loop {
        let (status, in_consumed, out_consumed) =
            decompress(decomp, input, &mut out, out_pos, flags);
        out_pos += out_consumed;
        if out_pos > max_bytes {
            return Err(InflateErr::LimitExceeded);
        }
        match status {
            TINFLStatus::Done => {
                out.truncate(out_pos);
                return Ok(out);
            }
            TINFLStatus::HasMoreOutput => {
                if in_consumed > input.len() {
                    return Err(InflateErr::BadData {
                        produced_any: out_pos > 0,
                    });
                }
                input = &input[in_consumed..];
                if out.len() >= cap_limit {
                    return Err(InflateErr::LimitExceeded);
                }
                let new_len = out.len().saturating_mul(2).min(cap_limit);
                out.resize(new_len, 0);
            }
            TINFLStatus::FailedCannotMakeProgress | TINFLStatus::NeedsMoreInput
                if zlib_header && out_pos > 0 =>
            {
                // Forgive PDF streams whose /Length cuts off the trailing Adler-32 checksum
                // after deflate output has already been produced.
                out.truncate(out_pos);
                return Ok(out);
            }
            _ => {
                return Err(InflateErr::BadData {
                    produced_any: out_pos > 0,
                });
            }
        }
    }
}

fn opt_int(p: &Dict, key: &[u8], default: i64, err: &'static str) -> Result<i64, Error> {
    match p.get(key) {
        None | Some(Object::Null) => Ok(default),
        Some(o) => o.as_int().ok_or(Error::Malformed(err)),
    }
}

fn predict(data: Vec<u8>, parm: Option<&Dict>, max_bytes: usize) -> Result<Vec<u8>, Error> {
    let Some(p) = parm else { return Ok(data) };
    let predictor = opt_int(p, b"Predictor", 1, "bad /Predictor")?;
    if predictor == 1 {
        return Ok(data);
    }
    if predictor != 2 && !(10..=15).contains(&predictor) {
        return Err(Error::Malformed("bad /Predictor"));
    }

    let colors_i64 = opt_int(p, b"Colors", 1, "bad /Colors")?;
    let colors = usize::try_from(colors_i64)
        .ok()
        .filter(|&c| (1..=MAX_COLORS).contains(&c))
        .ok_or(Error::Malformed("bad /Colors"))?;

    let bpc_i64 = opt_int(p, b"BitsPerComponent", 8, "bad /BitsPerComponent")?;
    let bpc = match bpc_i64 {
        1 | 2 | 4 | 8 | 16 => bpc_i64 as usize,
        _ => return Err(Error::Malformed("bad /BitsPerComponent")),
    };

    let columns_i64 = opt_int(p, b"Columns", 1, "bad /Columns")?;
    let columns = usize::try_from(columns_i64)
        .ok()
        .filter(|&c| c >= 1)
        .ok_or(Error::Malformed("bad /Columns"))?;

    let bits_per_pixel = colors
        .checked_mul(bpc)
        .ok_or(Error::Malformed("predictor overflow"))?;
    let bpp = bits_per_pixel.div_ceil(8);
    let row_bits = columns
        .checked_mul(bits_per_pixel)
        .ok_or(Error::Malformed("predictor overflow"))?;
    let row = row_bits.div_ceil(8);
    if row == 0 || row > max_bytes {
        return Err(Error::Malformed("predictor row exceeds size limit"));
    }

    if predictor == 2 {
        return unfilter_tiff(data, colors, bpc, columns, row);
    }
    unfilter_png(&data, bpp, row, max_bytes)
}

fn unfilter_png(data: &[u8], bpp: usize, row: usize, max_bytes: usize) -> Result<Vec<u8>, Error> {
    let stride = row
        .checked_add(1)
        .ok_or(Error::Malformed("predictor overflow"))?;
    if data.len() < 2 {
        return Ok(Vec::new());
    }
    // Reject giant `/Columns` padding amplification on tiny streams before allocating.
    if row > data.len() {
        return Err(Error::Malformed("predictor row exceeds stream length"));
    }
    let full_rows = data.len() / stride;
    let tail = data.len() % stride;
    let total_rows = full_rows + usize::from(tail >= 2);
    let out_len = total_rows
        .checked_mul(row)
        .filter(|&n| n <= max_bytes)
        .ok_or(Error::Malformed("predictor output exceeds size limit"))?;

    let mut out = vec![0u8; out_len];
    for (r, chunk) in data.chunks(stride).enumerate() {
        if chunk.len() < 2 {
            break;
        }
        let kind = chunk[0];
        let cur_start = r * row;
        let src = &chunk[1..];

        // Fused single-pass SWAR fast-path for full PNG Up rows (the dominant PDF XRef predictor).
        if r > 0 && kind == 2 && src.len() == row {
            let (before, rest) = out.split_at_mut(cur_start);
            let prev = &before[cur_start - row..cur_start];
            let cur = &mut rest[..row];
            unfilter_up_copy(cur, src, prev);
            continue;
        }

        out[cur_start..cur_start + src.len()].copy_from_slice(src);

        if r == 0 {
            let cur = &mut out[cur_start..cur_start + row];
            match kind {
                0 | 2 => {}
                1 | 4 => unfilter_sub(cur, bpp),
                3 => unfilter_avg_first_row(cur, bpp),
                _ => return Err(Error::Malformed("bad PNG predictor row")),
            }
        } else {
            let (before, rest) = out.split_at_mut(cur_start);
            let prev = &before[cur_start - row..cur_start];
            let cur = &mut rest[..row];
            match kind {
                0 => {}
                1 => unfilter_sub(cur, bpp),
                2 => unfilter_up(cur, prev),
                3 => unfilter_avg(cur, prev, bpp),
                4 => unfilter_paeth(cur, prev, bpp),
                _ => return Err(Error::Malformed("bad PNG predictor row")),
            }
        }
    }
    Ok(out)
}

/// Fused single-pass auto-vectorizable PNG Up unfilter (`dst[i] = src[i].wrapping_add(prev[i])`).
#[inline]
fn unfilter_up_copy(dst: &mut [u8], src: &[u8], prev: &[u8]) {
    let len = dst.len().min(src.len()).min(prev.len());
    for ((d, &s), &p) in dst[..len].iter_mut().zip(&src[..len]).zip(&prev[..len]) {
        *d = s.wrapping_add(p);
    }
}

#[inline]
fn unfilter_sub(cur: &mut [u8], bpp: usize) {
    if bpp == 1 {
        let mut acc = 0u8;
        for x in cur.iter_mut() {
            acc = acc.wrapping_add(*x);
            *x = acc;
        }
        return;
    }
    if bpp == 3 && cur.len() >= 3 {
        let (mut a0, mut a1, mut a2) = (cur[0], cur[1], cur[2]);
        let mut i = 3usize;
        while i + 3 <= cur.len() {
            a0 = cur[i].wrapping_add(a0);
            cur[i] = a0;
            a1 = cur[i + 1].wrapping_add(a1);
            cur[i + 1] = a1;
            a2 = cur[i + 2].wrapping_add(a2);
            cur[i + 2] = a2;
            i += 3;
        }
        for j in i..cur.len() {
            cur[j] = cur[j].wrapping_add(cur[j - 3]);
        }
        return;
    }
    if bpp == 4 && cur.len() >= 4 {
        let (mut a0, mut a1, mut a2, mut a3) = (cur[0], cur[1], cur[2], cur[3]);
        let mut i = 4usize;
        while i + 4 <= cur.len() {
            a0 = cur[i].wrapping_add(a0);
            cur[i] = a0;
            a1 = cur[i + 1].wrapping_add(a1);
            cur[i + 1] = a1;
            a2 = cur[i + 2].wrapping_add(a2);
            cur[i + 2] = a2;
            a3 = cur[i + 3].wrapping_add(a3);
            cur[i + 3] = a3;
            i += 4;
        }
        for j in i..cur.len() {
            cur[j] = cur[j].wrapping_add(cur[j - 4]);
        }
        return;
    }
    for i in bpp..cur.len() {
        cur[i] = cur[i].wrapping_add(cur[i - bpp]);
    }
}

#[inline]
fn unfilter_up(cur: &mut [u8], prev: &[u8]) {
    for (c, &p) in cur.iter_mut().zip(prev.iter()) {
        *c = c.wrapping_add(p);
    }
}

#[inline]
fn unfilter_avg_first_row(cur: &mut [u8], bpp: usize) {
    if bpp == 1 && !cur.is_empty() {
        let mut a = cur[0];
        for dst in &mut cur[1..] {
            a = dst.wrapping_add(a >> 1);
            *dst = a;
        }
        return;
    }
    for i in bpp..cur.len() {
        cur[i] = cur[i].wrapping_add(cur[i - bpp] >> 1);
    }
}

#[inline]
fn unfilter_avg(cur: &mut [u8], prev: &[u8], bpp: usize) {
    let len = cur.len().min(prev.len());
    let head = bpp.min(len);
    for (dst, &p) in cur[..head].iter_mut().zip(&prev[..head]) {
        *dst = dst.wrapping_add(p >> 1);
    }
    if bpp == 1 && len > 1 {
        let mut a = cur[0];
        for (dst, &b) in cur[1..len].iter_mut().zip(&prev[1..len]) {
            a = dst.wrapping_add(((a as u16 + b as u16) >> 1) as u8);
            *dst = a;
        }
        return;
    }
    for i in head..len {
        let a = cur[i - head] as u16;
        let b = prev[i] as u16;
        cur[i] = cur[i].wrapping_add(((a + b) >> 1) as u8);
    }
}

#[inline(always)]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let pa = (b - c).abs();
    let pb = (a - c).abs();
    let pc = (a + b - 2 * c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

#[inline]
fn unfilter_paeth(cur: &mut [u8], prev: &[u8], bpp: usize) {
    let len = cur.len().min(prev.len());
    let head = bpp.min(len);
    for (dst, &p) in cur[..head].iter_mut().zip(&prev[..head]) {
        *dst = dst.wrapping_add(p);
    }
    if bpp == 1 && len > 1 {
        let mut a = cur[0];
        let mut c = prev[0];
        for (dst, &b) in cur[1..len].iter_mut().zip(&prev[1..len]) {
            a = dst.wrapping_add(paeth(a, b, c));
            *dst = a;
            c = b;
        }
        return;
    }
    if head < len {
        let prev_c = &prev[..len - head];
        let prev_b = &prev[head..len];
        for i in 0..(len - head) {
            let a = cur[i];
            let b = prev_b[i];
            let c = prev_c[i];
            cur[i + head] = cur[i + head].wrapping_add(paeth(a, b, c));
        }
    }
}

/// TIFF Predictor 2 (horizontal differencing, ISO 32000-1 7.4.4.4), in-place.
fn unfilter_tiff(
    mut data: Vec<u8>,
    colors: usize,
    bpc: usize,
    columns: usize,
    row: usize,
) -> Result<Vec<u8>, Error> {
    if data.is_empty() {
        return Ok(data);
    }
    if row > data.len() {
        return Err(Error::Malformed("predictor row exceeds stream length"));
    }
    match bpc {
        8 => {
            for line in data.chunks_mut(row) {
                unfilter_sub(line, colors);
            }
        }
        16 => {
            let stride_bytes = colors
                .checked_mul(2)
                .ok_or(Error::Malformed("predictor overflow"))?;
            for line in data.chunks_mut(row) {
                let pairs = line.len() & !1;
                let mut i = stride_bytes;
                while i + 1 < pairs {
                    let prev = u16::from_be_bytes([
                        line[i - stride_bytes],
                        line[i - stride_bytes + 1],
                    ]);
                    let cur = u16::from_be_bytes([line[i], line[i + 1]]);
                    let sum = cur.wrapping_add(prev).to_be_bytes();
                    line[i] = sum[0];
                    line[i + 1] = sum[1];
                    i += 2;
                }
            }
        }
        1 | 2 | 4 => {
            let mask = (1u8 << bpc) - 1;
            let samples_per_byte = 8 / bpc;
            let total_samples = columns
                .checked_mul(colors)
                .ok_or(Error::Malformed("predictor overflow"))?;
            let mut prev_pixel = [0u8; MAX_COLORS];
            for line in data.chunks_mut(row) {
                prev_pixel[..colors].fill(0);
                let mut sample_idx = 0usize;
                for byte in line.iter_mut() {
                    let raw = *byte;
                    let mut rebuilt = 0u8;
                    for k in 0..samples_per_byte {
                        if sample_idx >= total_samples {
                            break;
                        }
                        let shift = 8 - bpc * (k + 1);
                        let diff = (raw >> shift) & mask;
                        let ch = sample_idx % colors;
                        let val = prev_pixel[ch].wrapping_add(diff) & mask;
                        prev_pixel[ch] = val;
                        rebuilt |= val << shift;
                        sample_idx += 1;
                    }
                    *byte = rebuilt;
                    if sample_idx >= total_samples {
                        break;
                    }
                }
            }
        }
        _ => return Err(Error::Malformed("bad /BitsPerComponent")),
    }
    Ok(data)
}

fn ascii_hex(data: &[u8], max_bytes: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::with_capacity((data.len() / 2).min(max_bytes));
    let mut hi: u8 = 0xFF;
    let mut i = 0usize;
    let len = data.len();
    let mut stage = [0u8; 64];
    while i < len {
        // Hoisted 8-hex -> 4-byte staging loop when nibble-aligned and within output budget.
        if hi == 0xFF {
            let max_quads = ((len - i) / 8).min(max_bytes.saturating_sub(out.len()) / 4);
            if max_quads > 0 {
                let mut produced = 0usize;
                let mut q = 0usize;
                while q < max_quads {
                    let h0 = HEX_VAL[data[i] as usize];
                    let h1 = HEX_VAL[data[i + 1] as usize];
                    let h2 = HEX_VAL[data[i + 2] as usize];
                    let h3 = HEX_VAL[data[i + 3] as usize];
                    let h4 = HEX_VAL[data[i + 4] as usize];
                    let h5 = HEX_VAL[data[i + 5] as usize];
                    let h6 = HEX_VAL[data[i + 6] as usize];
                    let h7 = HEX_VAL[data[i + 7] as usize];
                    if (h0 | h1 | h2 | h3 | h4 | h5 | h6 | h7) >= 16 {
                        break;
                    }
                    stage[produced] = (h0 << 4) | h1;
                    stage[produced + 1] = (h2 << 4) | h3;
                    stage[produced + 2] = (h4 << 4) | h5;
                    stage[produced + 3] = (h6 << 4) | h7;
                    produced += 4;
                    i += 8;
                    q += 1;
                    if produced == 64 {
                        out.extend_from_slice(&stage);
                        produced = 0;
                    }
                }
                if produced > 0 {
                    out.extend_from_slice(&stage[..produced]);
                }
                if i >= len {
                    break;
                }
            }
        }
        let b = data[i];
        i += 1;
        if b == b'>' {
            break;
        }
        let v = HEX_VAL[b as usize];
        if v < 16 {
            if hi == 0xFF {
                hi = v;
            } else {
                if out.len() >= max_bytes {
                    return Err(Error::Malformed("decoded stream exceeds size limit"));
                }
                out.push((hi << 4) | v);
                hi = 0xFF;
            }
        }
    }
    if hi != 0xFF {
        if out.len() >= max_bytes {
            return Err(Error::Malformed("decoded stream exceeds size limit"));
        }
        out.push(hi << 4);
    }
    Ok(out)
}

fn ascii85(data: &[u8], max_bytes: usize) -> Result<Vec<u8>, Error> {
    let body = data.strip_prefix(b"<~").unwrap_or(data);
    let mut out = Vec::with_capacity(((body.len() / 5) * 4 + 4).min(max_bytes));
    let mut group = [0u32; 5];
    let mut n = 0usize;
    let mut i = 0usize;
    let len = body.len();
    while i < len {
        // Hoisted unrolled 5-char -> 4-byte fast loop when tuple-aligned and within budget.
        if n == 0 {
            let mut rem_quads = max_bytes.saturating_sub(out.len()) / 4;
            while rem_quads > 0 && i + 5 <= len {
                let b0 = body[i];
                if b0 == b'z' {
                    out.extend_from_slice(&[0; 4]);
                    i += 1;
                    rem_quads -= 1;
                    continue;
                }
                let d0 = b0.wrapping_sub(b'!');
                let d1 = body[i + 1].wrapping_sub(b'!');
                let d2 = body[i + 2].wrapping_sub(b'!');
                let d3 = body[i + 3].wrapping_sub(b'!');
                let d4 = body[i + 4].wrapping_sub(b'!');
                if d0.max(d1).max(d2).max(d3).max(d4) >= 85 {
                    break;
                }
                let v = (d0 as u64) * 52_200_625
                    + (d1 as u64) * 614_125
                    + (d2 as u64) * 7_225
                    + (d3 as u64) * 85
                    + (d4 as u64);
                if v > u32::MAX as u64 {
                    return Err(Error::Malformed("bad ASCII85 data"));
                }
                out.extend_from_slice(&(v as u32).to_be_bytes());
                i += 5;
                rem_quads -= 1;
            }
            if i >= len {
                break;
            }
        }
        let b = body[i];
        i += 1;
        match b {
            b'~' => break,
            b'z' if n == 0 => {
                if out.len().saturating_add(4) > max_bytes {
                    return Err(Error::Malformed("decoded stream exceeds size limit"));
                }
                out.extend_from_slice(&[0; 4]);
            }
            b'!'..=b'u' => {
                group[n] = (b - b'!') as u32;
                n += 1;
                if n == 5 {
                    let v = (group[0] as u64) * 52_200_625
                        + (group[1] as u64) * 614_125
                        + (group[2] as u64) * 7_225
                        + (group[3] as u64) * 85
                        + (group[4] as u64);
                    let word =
                        u32::try_from(v).map_err(|_| Error::Malformed("bad ASCII85 data"))?;
                    if out.len().saturating_add(4) > max_bytes {
                        return Err(Error::Malformed("decoded stream exceeds size limit"));
                    }
                    out.extend_from_slice(&word.to_be_bytes());
                    n = 0;
                }
            }
            _ if crate::parse::is_white(b) => {}
            _ => return Err(Error::Malformed("bad ASCII85 data")),
        }
    }
    if n == 1 {
        return Err(Error::Malformed("bad ASCII85 data"));
    }
    if n > 1 {
        for g in group.iter_mut().skip(n) {
            *g = 84;
        }
        let v = (group[0] as u64) * 52_200_625
            + (group[1] as u64) * 614_125
            + (group[2] as u64) * 7_225
            + (group[3] as u64) * 85
            + (group[4] as u64);
        let word = u32::try_from(v).map_err(|_| Error::Malformed("bad ASCII85 data"))?;
        if out.len().saturating_add(n - 1) > max_bytes {
            return Err(Error::Malformed("decoded stream exceeds size limit"));
        }
        out.extend_from_slice(&word.to_be_bytes()[..n - 1]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flate_stream(raw: &[u8], parm: Option<Dict>) -> Stream {
        let mut dict = Dict::new().with(b"Filter", Object::name("FlateDecode"));
        if let Some(p) = parm {
            dict.set(b"DecodeParms", Object::Dict(p));
        }
        Stream {
            dict,
            data: miniz_oxide::deflate::compress_to_vec_zlib(raw, 6),
        }
    }

    fn png_encode_rows(rows: &[&[u8]], filters: &[u8], bpp: usize) -> Vec<u8> {
        let row_len = rows[0].len();
        let mut prev = vec![0u8; row_len];
        let mut out = Vec::with_capacity(rows.len() * (row_len + 1));
        for (&row, &kind) in rows.iter().zip(filters.iter()) {
            out.push(kind);
            for i in 0..row_len {
                let a = if i >= bpp { row[i - bpp] } else { 0 };
                let b = prev[i];
                let c = if i >= bpp { prev[i - bpp] } else { 0 };
                let pred = match kind {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => ((a as u16 + b as u16) >> 1) as u8,
                    4 => paeth(a, b, c),
                    _ => unreachable!(),
                };
                out.push(row[i].wrapping_sub(pred));
            }
            prev.copy_from_slice(row);
        }
        out
    }

    #[test]
    fn high_ratio_zlib_bomb_is_rejected_without_oom() {
        // 65 MiB of zeros compresses to ~310 KiB (>200:1 ratio) — above MAX_DECODED_BYTES (64 MiB).
        let zeros = vec![0u8; MAX_DECODED_BYTES + 1024 * 1024];
        let compressed = miniz_oxide::deflate::compress_to_vec_zlib(&zeros, 1);
        assert!(
            compressed.len() < 512 * 1024,
            "bomb should be compact: {}",
            compressed.len()
        );
        drop(zeros);

        let stream = Stream {
            dict: Dict::new().with(b"Filter", Object::name("FlateDecode")),
            data: compressed,
        };
        assert_eq!(
            decode(&stream),
            Err(Error::Malformed("decompressed stream exceeds size limit"))
        );
    }

    #[test]
    fn inflate_exact_limit_succeeds_and_limit_plus_one_fails() {
        let exact = vec![0x42u8; 4096];
        let over = vec![0x42u8; 4097];
        assert_eq!(
            decode_with_limit(&flate_stream(&exact, None), 4096).unwrap(),
            exact
        );
        assert_eq!(
            decode_with_limit(&flate_stream(&over, None), 4096),
            Err(Error::Malformed("decompressed stream exceeds size limit"))
        );
        // Zero-byte payload at limit 0 also works, while 1 byte fails.
        assert_eq!(
            decode_with_limit(&flate_stream(&[], None), 0).unwrap(),
            Vec::<u8>::new()
        );
        assert_eq!(
            decode_with_limit(&flate_stream(&[1], None), 0),
            Err(Error::Malformed("decompressed stream exceeds size limit"))
        );
    }

    #[test]
    fn inflate_accepts_raw_deflate_and_missing_adler32_trailer() {
        let payload = b"hello vellum pdf stream payload 1234567890";
        // Raw deflate (no zlib header).
        let raw = miniz_oxide::deflate::compress_to_vec(payload, 6);
        let s_raw = Stream {
            dict: Dict::new().with(b"Filter", Object::name("FlateDecode")),
            data: raw,
        };
        assert_eq!(decode(&s_raw).unwrap(), payload);

        // Zlib missing its 4-byte Adler-32 trailer.
        let mut z = miniz_oxide::deflate::compress_to_vec_zlib(payload, 6);
        z.truncate(z.len() - 4);
        let s_trunc = Stream {
            dict: Dict::new().with(b"Filter", Object::name("FlateDecode")),
            data: z,
        };
        assert_eq!(decode(&s_trunc).unwrap(), payload);
    }

    #[test]
    fn predictor_rejects_overflow_giant_columns_and_invalid_params() {
        let payload = vec![0u8; 16];
        let cases = [
            // Arithmetic overflow on Columns * Colors * BitsPerComponent.
            Dict::new()
                .with(b"Predictor", 12i64)
                .with(b"Colors", 4i64)
                .with(b"BitsPerComponent", 16i64)
                .with(b"Columns", i64::MAX),
            // Giant columns exceeding MAX_DECODED_BYTES (multi-GiB OOM).
            Dict::new()
                .with(b"Predictor", 12i64)
                .with(b"Columns", 2_000_000_000i64),
            // Under MAX_DECODED_BYTES, still giant amplification over a 16-byte stream.
            Dict::new()
                .with(b"Predictor", 12i64)
                .with(b"Columns", 10_000_000i64),
            // TIFF giant columns amplification.
            Dict::new()
                .with(b"Predictor", 2i64)
                .with(b"Columns", 10_000_000i64),
            // Invalid BitsPerComponent (not in 1, 2, 4, 8, 16).
            Dict::new()
                .with(b"Predictor", 12i64)
                .with(b"BitsPerComponent", 7i64)
                .with(b"Columns", 4i64),
            Dict::new()
                .with(b"Predictor", 12i64)
                .with(b"BitsPerComponent", 0i64)
                .with(b"Columns", 4i64),
            Dict::new()
                .with(b"Predictor", 12i64)
                .with(b"BitsPerComponent", -8i64)
                .with(b"Columns", 4i64),
            // Invalid Colors.
            Dict::new()
                .with(b"Predictor", 12i64)
                .with(b"Colors", 0i64)
                .with(b"Columns", 4i64),
            Dict::new()
                .with(b"Predictor", 12i64)
                .with(b"Colors", 1000i64)
                .with(b"Columns", 4i64),
            // Invalid Columns.
            Dict::new()
                .with(b"Predictor", 12i64)
                .with(b"Columns", 0i64),
            Dict::new()
                .with(b"Predictor", 12i64)
                .with(b"Columns", -5i64),
            // Invalid Predictor.
            Dict::new().with(b"Predictor", 0i64).with(b"Columns", 4i64),
            Dict::new().with(b"Predictor", 3i64).with(b"Columns", 4i64),
            Dict::new().with(b"Predictor", 99i64).with(b"Columns", 4i64),
        ];
        for parm in cases {
            let s = flate_stream(&payload, Some(parm.clone()));
            assert!(
                matches!(decode(&s), Err(Error::Malformed(_))),
                "expected Malformed for {parm:?}"
            );
        }
    }

    #[test]
    fn huge_filter_chain_and_bad_filter_entries_are_rejected() {
        let chain = vec![Object::name("FlateDecode"); MAX_FILTER_CHAIN + 1];
        let s = Stream {
            dict: Dict::new().with(b"Filter", Object::Array(chain)),
            data: vec![],
        };
        assert_eq!(decode(&s), Err(Error::Malformed("too many stream filters")));

        let bad_entry = Stream {
            dict: Dict::new().with(b"Filter", Object::Array(vec![Object::Int(42)])),
            data: vec![],
        };
        assert_eq!(decode(&bad_entry), Err(Error::Malformed("bad /Filter")));
    }

    #[test]
    fn ascii85_bomb_and_overflow_are_rejected() {
        // Each 'z' expands to 4 zero bytes: 2048 'z' -> 8192 bytes > limit 4096.
        let bomb = Stream {
            dict: Dict::new().with(b"Filter", Object::name("ASCII85Decode")),
            data: vec![b'z'; 2048],
        };
        assert_eq!(
            decode_with_limit(&bomb, 4096),
            Err(Error::Malformed("decoded stream exceeds size limit"))
        );

        // `uuuuu` exceeds u32::MAX.
        let overflow = Stream {
            dict: Dict::new().with(b"Filter", Object::name("ASCII85Decode")),
            data: b"uuuuu~>".to_vec(),
        };
        assert_eq!(decode(&overflow), Err(Error::Malformed("bad ASCII85 data")));

        // Single trailing char is invalid ASCII85.
        let single = Stream {
            dict: Dict::new().with(b"Filter", Object::name("ASCII85Decode")),
            data: b"a~>".to_vec(),
        };
        assert_eq!(decode(&single), Err(Error::Malformed("bad ASCII85 data")));
    }

    #[test]
    fn flate_png_predictors_round_trip_all_filter_types_and_bpps() {
        for (colors, bpc, columns) in [
            (1usize, 8usize, 17usize),
            (3, 8, 9),
            (4, 8, 7),
            (3, 16, 5),
            (1, 4, 11),
        ] {
            let bpp = (colors * bpc).div_ceil(8);
            let row_len = (columns * colors * bpc).div_ceil(8);
            let mut rows_owned = Vec::new();
            for r in 0..8usize {
                let mut row = Vec::with_capacity(row_len);
                for c in 0..row_len {
                    row.push(((r * 37 + c * 13 + (r ^ c) * 7) & 0xff) as u8);
                }
                rows_owned.push(row);
            }
            let row_refs: Vec<&[u8]> = rows_owned.iter().map(Vec::as_slice).collect();
            let expected: Vec<u8> = rows_owned.iter().flatten().copied().collect();

            // Exercise every filter type on both row 0 (prev=0) and subsequent rows.
            for first_kind in 0u8..=4 {
                let filters: Vec<u8> = (0..rows_owned.len())
                    .map(|i| {
                        if i == 0 {
                            first_kind
                        } else {
                            (i as u8 + first_kind) % 5
                        }
                    })
                    .collect();
                let encoded = png_encode_rows(&row_refs, &filters, bpp);
                let parm = Dict::new()
                    .with(b"Predictor", 15i64)
                    .with(b"Colors", colors as i64)
                    .with(b"BitsPerComponent", bpc as i64)
                    .with(b"Columns", columns as i64);
                let decoded = decode(&flate_stream(&encoded, Some(parm))).unwrap();
                assert_eq!(
                    decoded, expected,
                    "PNG mismatch for colors={colors} bpc={bpc} cols={columns} first={first_kind}"
                );
            }
        }
    }

    #[test]
    fn flate_tiff_predictor2_round_trips_all_bpcs() {
        // 8-bit grayscale and RGB.
        for (colors, columns) in [(1usize, 13usize), (3, 9), (4, 5)] {
            let row_len = columns * colors;
            let mut expected = Vec::new();
            let mut encoded = Vec::new();
            for r in 0..5usize {
                let row: Vec<u8> = (0..row_len)
                    .map(|i| ((r * 29 + i * 17 + 3) & 0xff) as u8)
                    .collect();
                expected.extend_from_slice(&row);
                for i in 0..row_len {
                    let prev = if i >= colors { row[i - colors] } else { 0 };
                    encoded.push(row[i].wrapping_sub(prev));
                }
            }
            let parm = Dict::new()
                .with(b"Predictor", 2i64)
                .with(b"Colors", colors as i64)
                .with(b"BitsPerComponent", 8i64)
                .with(b"Columns", columns as i64);
            assert_eq!(
                decode(&flate_stream(&encoded, Some(parm))).unwrap(),
                expected
            );
        }

        // 16-bit RGB big-endian samples.
        let (colors, columns) = (3usize, 6usize);
        let mut expected = Vec::new();
        let mut encoded = Vec::new();
        for r in 0..4u16 {
            let samples: Vec<u16> = (0..(columns * colors) as u16)
                .map(|i| r.wrapping_mul(1000).wrapping_add(i.wrapping_mul(311)))
                .collect();
            for &s in &samples {
                expected.extend_from_slice(&s.to_be_bytes());
            }
            for (i, &s) in samples.iter().enumerate() {
                let prev = if i >= colors { samples[i - colors] } else { 0 };
                encoded.extend_from_slice(&s.wrapping_sub(prev).to_be_bytes());
            }
        }
        let parm = Dict::new()
            .with(b"Predictor", 2i64)
            .with(b"Colors", colors as i64)
            .with(b"BitsPerComponent", 16i64)
            .with(b"Columns", columns as i64);
        assert_eq!(
            decode(&flate_stream(&encoded, Some(parm))).unwrap(),
            expected
        );

        // Sub-byte 1, 2, 4 bpc with trailing partial byte in row.
        for (bpc, colors, columns) in [(1usize, 1usize, 11usize), (2, 3, 5), (4, 3, 5)] {
            let mask = (1u8 << bpc) - 1;
            let spb = 8 / bpc;
            let row_len = (columns * colors * bpc).div_ceil(8);
            let mut expected = Vec::new();
            let mut encoded = Vec::new();
            for r in 0..4usize {
                let samples: Vec<u8> = (0..columns * colors)
                    .map(|i| ((r * 5 + i * 3 + 1) as u8) & mask)
                    .collect();
                let mut exp_row = vec![0u8; row_len];
                let mut enc_row = vec![0u8; row_len];
                for (i, &val) in samples.iter().enumerate() {
                    let prev = if i >= colors { samples[i - colors] } else { 0 };
                    let diff = val.wrapping_sub(prev) & mask;
                    let byte_idx = i / spb;
                    let shift = 8 - bpc * ((i % spb) + 1);
                    exp_row[byte_idx] |= val << shift;
                    enc_row[byte_idx] |= diff << shift;
                }
                expected.extend_from_slice(&exp_row);
                encoded.extend_from_slice(&enc_row);
            }
            let parm = Dict::new()
                .with(b"Predictor", 2i64)
                .with(b"Colors", colors as i64)
                .with(b"BitsPerComponent", bpc as i64)
                .with(b"Columns", columns as i64);
            assert_eq!(
                decode(&flate_stream(&encoded, Some(parm))).unwrap(),
                expected,
                "TIFF mismatch for bpc={bpc} colors={colors} cols={columns}"
            );
        }
    }

    #[test]
    fn chained_ascii_and_flate_round_trip() {
        let payload = b"Vellum chained filter test!";
        let z = miniz_oxide::deflate::compress_to_vec_zlib(payload, 6);
        let hex: Vec<u8> = z
            .iter()
            .flat_map(|b| format!("{b:02X}").into_bytes())
            .chain(std::iter::once(b'>'))
            .collect();
        let stream = Stream {
            dict: Dict::new().with(
                b"Filter",
                Object::Array(vec![
                    Object::name("ASCIIHexDecode"),
                    Object::name("FlateDecode"),
                ]),
            ),
            data: hex,
        };
        assert_eq!(decode(&stream).unwrap(), payload);
    }

    #[test]
    fn bench_codecs_before_vs_after() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. ASCIIHexDecode: 128 KiB hex -> 64 KiB bytes
        let raw: Vec<u8> = (0..65536).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        let mut hex = Vec::with_capacity(raw.len() * 2 + 1);
        for &b in &raw {
            hex.push(b"0123456789ABCDEF"[(b >> 4) as usize]);
            hex.push(b"0123456789ABCDEF"[(b & 0xF) as usize]);
        }
        hex.push(b'>');

        let baseline_hex = |data: &[u8]| -> Vec<u8> {
            let mut out = Vec::with_capacity(data.len() / 2);
            let mut hi = None;
            for &b in data {
                if b == b'>' {
                    break;
                }
                let v = match b {
                    b'0'..=b'9' => b - b'0',
                    b'a'..=b'f' => b - b'a' + 10,
                    b'A'..=b'F' => b - b'A' + 10,
                    _ => continue,
                };
                match hi.take() {
                    Some(h) => out.push((h << 4) | v),
                    None => hi = Some(v),
                }
            }
            if let Some(h) = hi {
                out.push(h << 4);
            }
            out
        };

        let iters = if cfg!(debug_assertions) { 4 } else { 200 };
        let t0 = Instant::now();
        let mut out_b = Vec::new();
        for _ in 0..iters {
            out_b = baseline_hex(black_box(&hex));
        }
        let dt_hb = t0.elapsed();

        let t1 = Instant::now();
        let mut out_a = Vec::new();
        for _ in 0..iters {
            out_a = ascii_hex(black_box(&hex), MAX_DECODED_BYTES).unwrap();
        }
        let dt_ha = t1.elapsed();
        assert_eq!(out_a, out_b);
        assert_eq!(out_a, raw);

        // 2. ASCII85Decode: ~80 KiB -> 64 KiB bytes
        let mut a85 = b"<~".to_vec();
        for chunk in raw.chunks(4) {
            let mut val = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if val == 0 {
                a85.push(b'z');
                continue;
            }
            let mut digits = [0u8; 5];
            for k in (0..5).rev() {
                digits[k] = (val % 85) as u8 + b'!';
                val /= 85;
            }
            a85.extend_from_slice(&digits);
        }
        a85.extend_from_slice(b"~>");

        let baseline_a85 = |data: &[u8]| -> Vec<u8> {
            let mut out = Vec::with_capacity(data.len());
            let mut group = [0u32; 5];
            let mut n = 0;
            let body = data.strip_prefix(b"<~").unwrap_or(data);
            for &b in body {
                match b {
                    b'~' => break,
                    b'z' if n == 0 => out.extend_from_slice(&[0; 4]),
                    b'!'..=b'u' => {
                        group[n] = (b - b'!') as u32;
                        n += 1;
                        if n == 5 {
                            let v = group.iter().fold(0u64, |acc, &d| acc * 85 + d as u64);
                            out.extend_from_slice(&(v as u32).to_be_bytes());
                            n = 0;
                        }
                    }
                    _ => {}
                }
            }
            out
        };

        let t2 = Instant::now();
        let mut a85_b = Vec::new();
        for _ in 0..iters {
            a85_b = baseline_a85(black_box(&a85));
        }
        let dt_a85b = t2.elapsed();

        let t3 = Instant::now();
        let mut a85_a = Vec::new();
        for _ in 0..iters {
            a85_a = ascii85(black_box(&a85), MAX_DECODED_BYTES).unwrap();
        }
        let dt_a85a = t3.elapsed();
        assert_eq!(a85_a, a85_b);
        assert_eq!(a85_a, raw);

        // 3. Reusable InflateScratch vs per-call Box<DecompressorOxide> on 50 small streams
        let compressed = miniz_oxide::deflate::compress_to_vec_zlib(&raw[..4096], 4);
        let stream = Stream {
            dict: Dict::new().with(b"Filter", Object::name("FlateDecode")),
            data: compressed,
        };
        let iters_fl = if cfg!(debug_assertions) { 5 } else { 400 };
        let t4 = Instant::now();
        for _ in 0..iters_fl {
            black_box(decode(black_box(&stream)).unwrap());
        }
        let dt_flb = t4.elapsed();

        let mut scratch = InflateScratch::new();
        let t5 = Instant::now();
        for _ in 0..iters_fl {
            black_box(decode_with_scratch(black_box(&stream), &mut scratch).unwrap());
        }
        let dt_fla = t5.elapsed();

        // 4. PNG Up Predictor (1024 rows x 64 bytes): scalar copy+add vs fused SWAR unfilter_up_copy
        let row_w = 64usize;
        let rows_n = 1024usize;
        let mut png_in = Vec::with_capacity(rows_n * (row_w + 1));
        for r in 0..rows_n {
            png_in.push(2); // PNG Up
            for c in 0..row_w {
                png_in.push(((r * 13 + c * 7 + 1) & 0xFF) as u8);
            }
        }
        let baseline_png_up = |data: &[u8], row: usize| -> Vec<u8> {
            let stride = row + 1;
            let total = data.len() / stride;
            let mut out = vec![0u8; total * row];
            for (r, chunk) in data.chunks(stride).enumerate() {
                let cur_start = r * row;
                out[cur_start..cur_start + row].copy_from_slice(&chunk[1..]);
                if r > 0 {
                    let (before, rest) = out.split_at_mut(cur_start);
                    let prev = &before[cur_start - row..cur_start];
                    let cur = &mut rest[..row];
                    for (c, &p) in cur.iter_mut().zip(prev.iter()) {
                        *c = c.wrapping_add(p);
                    }
                }
            }
            out
        };
        let iters_png = if cfg!(debug_assertions) { 4 } else { 400 };
        let t6 = Instant::now();
        let mut pb = Vec::new();
        for _ in 0..iters_png {
            pb = baseline_png_up(black_box(&png_in), row_w);
        }
        let dt_pb = t6.elapsed();
        let t7 = Instant::now();
        let mut pa = Vec::new();
        for _ in 0..iters_png {
            pa = unfilter_png(black_box(&png_in), 1, row_w, MAX_DECODED_BYTES).unwrap();
        }
        let dt_pa = t7.elapsed();
        assert_eq!(pa, pb);

        eprintln!(
            "[filters] ASCIIHex 64KiB x{iters}: BEFORE={dt_hb:?} -> AFTER={dt_ha:?} ({:.2}x)\n\
             [filters] ASCII85  64KiB x{iters}: BEFORE={dt_a85b:?} -> AFTER={dt_a85a:?} ({:.2}x)\n\
             [filters] Flate 4KiB x{iters_fl}: fresh={dt_flb:?} -> InflateScratch={dt_fla:?} ({:.2}x)\n\
             [filters] PNG-Up 64KiB x{iters_png}: BEFORE={dt_pb:?} -> AFTER={dt_pa:?} ({:.2}x)",
            dt_hb.as_secs_f64() / dt_ha.as_secs_f64().max(1e-12),
            dt_a85b.as_secs_f64() / dt_a85a.as_secs_f64().max(1e-12),
            dt_flb.as_secs_f64() / dt_fla.as_secs_f64().max(1e-12),
            dt_pb.as_secs_f64() / dt_pa.as_secs_f64().max(1e-12),
        );
    }
}
