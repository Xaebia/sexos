//! Stream decoding: enough to read cross-reference and object streams.

use crate::cos::{Dict, Object, Stream};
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

/// Decodes a stream's data through its `/Filter` chain with the default output budget.
pub fn decode(stream: &Stream) -> Result<Vec<u8>, Error> {
    decode_with_limit(stream, MAX_DECODED_BYTES)
}

pub(crate) fn decode_with_limit(stream: &Stream, max_bytes: usize) -> Result<Vec<u8>, Error> {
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
    let mut data = stream.data.clone();
    if filters.is_empty() && data.len() > max_bytes {
        return Err(Error::Malformed("stream exceeds size limit"));
    }
    for (i, f) in filters.iter().enumerate() {
        let parm = parms.get(i).copied().flatten();
        data = match *f {
            b"FlateDecode" | b"Fl" => predict(inflate(&data, max_bytes)?, parm, max_bytes)?,
            b"ASCIIHexDecode" | b"AHx" => ascii_hex(&data, max_bytes)?,
            b"ASCII85Decode" | b"A85" => ascii85(&data, max_bytes)?,
            _ => return Err(Error::Unsupported("stream filter")),
        };
    }
    Ok(data)
}

enum InflateErr {
    LimitExceeded,
    BadData { produced_any: bool },
}

fn inflate(data: &[u8], max_bytes: usize) -> Result<Vec<u8>, Error> {
    match inflate_bounded(data, true, max_bytes) {
        Ok(out) => Ok(out),
        Err(InflateErr::LimitExceeded) => {
            Err(Error::Malformed("decompressed stream exceeds size limit"))
        }
        Err(InflateErr::BadData { produced_any: false }) => {
            match inflate_bounded(data, false, max_bytes) {
                Ok(out) => Ok(out),
                Err(InflateErr::LimitExceeded) => {
                    Err(Error::Malformed("decompressed stream exceeds size limit"))
                }
                Err(InflateErr::BadData { .. }) => Err(Error::Malformed("bad deflate data")),
            }
        }
        Err(InflateErr::BadData { produced_any: true }) => Err(Error::Malformed("bad deflate data")),
    }
}

fn inflate_bounded(
    mut input: &[u8],
    zlib_header: bool,
    max_bytes: usize,
) -> Result<Vec<u8>, InflateErr> {
    use miniz_oxide::inflate::core::{decompress, inflate_flags, DecompressorOxide};
    use miniz_oxide::inflate::TINFLStatus;

    let mut flags = inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF;
    if zlib_header {
        flags |= inflate_flags::TINFL_FLAG_PARSE_ZLIB_HEADER;
    }

    // Allow up to `max_bytes + 1` in the scratch buffer so an exact `max_bytes` stream
    // reaches `Done` cleanly while `max_bytes + 1` triggers `LimitExceeded` immediately.
    let cap_limit = max_bytes.saturating_add(1);
    let initial = input
        .len()
        .saturating_mul(2)
        .clamp(256, 65536)
        .min(cap_limit)
        .max(1);
    let mut out = vec![0u8; initial];
    let mut decomp = Box::<DecompressorOxide>::default();
    let mut out_pos = 0usize;

    loop {
        let (status, in_consumed, out_consumed) =
            decompress(&mut decomp, input, &mut out, out_pos, flags);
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
            Some(h) => {
                if out.len() >= max_bytes {
                    return Err(Error::Malformed("decoded stream exceeds size limit"));
                }
                out.push(h << 4 | v);
            }
            None => hi = Some(v),
        }
    }
    if let Some(h) = hi {
        if out.len() >= max_bytes {
            return Err(Error::Malformed("decoded stream exceeds size limit"));
        }
        out.push(h << 4);
    }
    Ok(out)
}

fn ascii85(data: &[u8], max_bytes: usize) -> Result<Vec<u8>, Error> {
    let mut out = Vec::with_capacity(data.len().min(max_bytes));
    let mut group = [0u32; 5];
    let mut n = 0;
    let body = data.strip_prefix(b"<~").unwrap_or(data);
    for &b in body {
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
                    let v = group.iter().fold(0u64, |acc, &d| acc * 85 + d as u64);
                    let word = u32::try_from(v).map_err(|_| Error::Malformed("bad ASCII85 data"))?;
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
        let v = group.iter().fold(0u64, |acc, &d| acc * 85 + d as u64);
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
        assert!(compressed.len() < 512 * 1024, "bomb should be compact: {}", compressed.len());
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
        assert_eq!(decode_with_limit(&flate_stream(&exact, None), 4096).unwrap(), exact);
        assert_eq!(
            decode_with_limit(&flate_stream(&over, None), 4096),
            Err(Error::Malformed("decompressed stream exceeds size limit"))
        );
        // Zero-byte payload at limit 0 also works, while 1 byte fails.
        assert_eq!(decode_with_limit(&flate_stream(&[], None), 0).unwrap(), Vec::<u8>::new());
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
        for (colors, bpc, columns) in [(1usize, 8usize, 17usize), (3, 8, 9), (4, 8, 7), (3, 16, 5), (1, 4, 11)] {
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
                    .map(|i| if i == 0 { first_kind } else { (i as u8 + first_kind) % 5 })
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
            assert_eq!(decode(&flate_stream(&encoded, Some(parm))).unwrap(), expected);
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
        assert_eq!(decode(&flate_stream(&encoded, Some(parm))).unwrap(), expected);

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
                Object::Array(vec![Object::name("ASCIIHexDecode"), Object::name("FlateDecode")]),
            ),
            data: hex,
        };
        assert_eq!(decode(&stream).unwrap(), payload);
    }
}
