// SPDX-License-Identifier: Apache-2.0 OR MIT
//! Zero-dependency standards-compliant RGB8 PNG encoder (CRC32 + Adler-32 + zlib stored blocks)
//! and Inferno colormap for tile SPP/surprise visualization.

use std::fs;
use std::io;
use std::path::Path;

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &b in data {
        s1 = (s1 + b as u32) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    (s2 << 16) | s1
}

fn write_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let c = crc32(&out[start..]);
    out.extend_from_slice(&c.to_be_bytes());
}

/// Encode an RGB8 image (`pixels.len() == width * height * 3`) into valid PNG bytes.
pub fn encode_rgb8_png(width: u32, height: u32, pixels: &[u8]) -> Vec<u8> {
    assert_eq!(pixels.len(), (width as usize) * (height as usize) * 3);

    // Filter-0 scanlines.
    let stride = (width as usize) * 3;
    let mut raw = Vec::with_capacity((height as usize) * (stride + 1));
    for y in 0..height as usize {
        raw.push(0u8);
        raw.extend_from_slice(&pixels[y * stride..(y + 1) * stride]);
    }

    // Zlib stream using RFC 1951 uncompressed stored blocks (<= 65535 bytes each).
    let mut z = Vec::with_capacity(raw.len() + 64);
    z.push(0x78); // CMF: deflate, 32K window
    z.push(0x01); // FLG: no dict, check bits valid ((0x78*256+0x01) % 31 == 0)

    let max_block = 65_535usize;
    let mut pos = 0usize;
    while pos < raw.len() {
        let rem = raw.len() - pos;
        let len = rem.min(max_block);
        let is_final = pos + len == raw.len();
        z.push(if is_final { 0x01 } else { 0x00 });
        let len_u16 = len as u16;
        z.extend_from_slice(&len_u16.to_le_bytes());
        z.extend_from_slice(&(!len_u16).to_le_bytes());
        z.extend_from_slice(&raw[pos..pos + len]);
        pos += len;
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut out = Vec::with_capacity(z.len() + 128);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // RGB color type
    ihdr[10] = 0; // compression
    ihdr[11] = 0; // filter
    ihdr[12] = 0; // interlace
    write_chunk(&mut out, b"IHDR", &ihdr);
    write_chunk(&mut out, b"IDAT", &z);
    write_chunk(&mut out, b"IEND", &[]);
    out
}

pub fn write_rgb8_png(path: impl AsRef<Path>, width: u32, height: u32, pixels: &[u8]) -> io::Result<()> {
    let bytes = encode_rgb8_png(width, height, pixels);
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, bytes)
}

/// Nearest-neighbor upscale for crisp side-by-side visual inspection without blurring noise.
pub fn upscale_nn(width: usize, height: usize, pixels: &[u8], scale: usize) -> (u32, u32, Vec<u8>) {
    let ow = width * scale;
    let oh = height * scale;
    let mut out = vec![0u8; ow * oh * 3];
    for y in 0..height {
        for x in 0..width {
            let src = (y * width + x) * 3;
            let r = pixels[src];
            let g = pixels[src + 1];
            let b = pixels[src + 2];
            for sy in 0..scale {
                let row = (y * scale + sy) * ow * 3;
                for sx in 0..scale {
                    let dst = row + (x * scale + sx) * 3;
                    out[dst] = r;
                    out[dst + 1] = g;
                    out[dst + 2] = b;
                }
            }
        }
    }
    (ow as u32, oh as u32, out)
}

/// Smooth Inferno perceptual colormap for `[0, 1]`.
pub fn inferno(t: f32) -> [u8; 3] {
    const STOPS: [[f32; 3]; 9] = [
        [0.001, 0.000, 0.014],
        [0.087, 0.043, 0.228],
        [0.258, 0.039, 0.407],
        [0.416, 0.090, 0.432],
        [0.578, 0.148, 0.404],
        [0.736, 0.216, 0.330],
        [0.865, 0.317, 0.226],
        [0.964, 0.488, 0.095],
        [0.988, 0.998, 0.645],
    ];
    let x = t.clamp(0.0, 1.0) * (STOPS.len() - 1) as f32;
    let i0 = (x.floor() as usize).min(STOPS.len() - 2);
    let f = x - i0 as f32;
    let a = STOPS[i0];
    let b = STOPS[i0 + 1];
    let lerp = |u: f32, v: f32| ((u + (v - u) * f).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    [lerp(a[0], b[0]), lerp(a[1], b[1]), lerp(a[2], b[2])]
}
