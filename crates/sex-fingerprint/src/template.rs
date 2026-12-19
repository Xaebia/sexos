// SPDX-License-Identifier: GPL-3.0-only
//! Minutiae / ridge-orientation template extraction and 1:N biometric matching (`#![no_std]` + `alloc`).
//!
//! Security policy: biometric templates MUST NEVER be persisted as plaintext files on disk.
//! Any persistent storage of an [`EnrolledPrint`] blob MUST go through the Leeloo keychain
//! (`sex_app::keychain::seal` / `sex_app::keychain::add`), and sensors with `supports_moc = true`
//! prefer hardware Match-on-Chip where templates stay inside the sensor's secure element.

use alloc::vec::Vec;
use crate::protocol::{FingerprintError, RawImage};

/// Maximum ridge minutiae stored in a single extracted template.
pub const MAX_MINUTIAE: usize = 48;

/// Grid dimensions for coarse ridge-orientation histogram matching.
pub const GRID_W: usize = 8;
pub const GRID_H: usize = 8;

/// Type of local ridge feature detected in the normalized image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MinutiaKind {
    Ending,
    Bifurcation,
}

/// One quantized local ridge feature `(x, y, angle, kind)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Minutia {
    pub x: u16,
    pub y: u16,
    /// Orientation angle quantized into `0..=255` (`256 == 180°`).
    pub angle: u8,
    pub kind: MinutiaKind,
    pub strength: u16,
}

/// Compact biometric template extracted from a raw sensor image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FingerprintTemplate {
    pub width: u16,
    pub height: u16,
    pub quality: u8,
    /// Normalized 8x8 block gradient orientation histogram (`0..=7` dominant bin per cell).
    pub orientation_grid: [u8; GRID_W * GRID_H],
    /// Quantized local ridge minutiae sorted by strength descending.
    pub minutiae: Vec<Minutia>,
}

/// Extract a biometric template from a raw grayscale image.
pub fn extract_template(img: &RawImage) -> Result<FingerprintTemplate, FingerprintError> {
    let quality = img.quality()?;
    if quality.score < 20 || quality.contrast < 16 || quality.coverage_pct < 10 {
        return Err(FingerprintError::LowQualityImage);
    }

    let w = img.width as usize;
    let h = img.height as usize;
    if w < 16 || h < 16 {
        return Err(FingerprintError::InvalidDimensions);
    }
    let px = &img.pixels[..w * h];

    // 1. Compute 8x8 block dominant ridge orientation & local corner/ridge strength.
    let mut orientation_grid = [0u8; GRID_W * GRID_H];
    let mut cell_bins = [[0u32; 8]; GRID_W * GRID_H];
    let mut candidates: Vec<Minutia> = Vec::new();

    for y in 1..(h - 1) {
        let cy = (y * GRID_H / h).min(GRID_H - 1);
        for x in 1..(w - 1) {
            let cx = (x * GRID_W / w).min(GRID_W - 1);
            let idx = y * w + x;
            let gx = (px[idx + 1] as i32) - (px[idx - 1] as i32);
            let gy = (px[idx + w] as i32) - (px[idx - w] as i32);
            let mag = (gx.abs() + gy.abs()) as u32;
            if mag < 12 {
                continue;
            }
            let bin = quantize_angle_bin(gx, gy);
            cell_bins[cy * GRID_W + cx][bin] += mag;

            // Detect local ridge endings / bifurcations via 3x3 directional curvature contrast.
            if (x % 4 == 2) && (y % 4 == 2) && mag >= 28 {
                let lap = (4 * px[idx] as i32)
                    - (px[idx - 1] as i32 + px[idx + 1] as i32 + px[idx - w] as i32 + px[idx + w] as i32);
                let kind = if lap >= 0 { MinutiaKind::Ending } else { MinutiaKind::Bifurcation };
                let angle = ((bin * 32) & 0xFF) as u8;
                let strength = (mag + lap.unsigned_abs()).min(u16::MAX as u32) as u16;
                candidates.push(Minutia {
                    x: x as u16,
                    y: y as u16,
                    angle,
                    kind,
                    strength,
                });
            }
        }
    }

    for (cell_idx, bins) in cell_bins.iter().enumerate() {
        let mut best_bin = 0usize;
        let mut best_val = 0u32;
        for (b, &v) in bins.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_bin = b;
            }
        }
        orientation_grid[cell_idx] = best_bin as u8;
    }

    candidates.sort_by(|a, b| b.strength.cmp(&a.strength).then(a.y.cmp(&b.y)).then(a.x.cmp(&b.x)));
    candidates.truncate(MAX_MINUTIAE);

    if candidates.is_empty() {
        return Err(FingerprintError::LowQualityImage);
    }

    Ok(FingerprintTemplate {
        width: img.width,
        height: img.height,
        quality: quality.score,
        orientation_grid,
        minutiae: candidates,
    })
}

/// Quantize `(gx, gy)` orientation into 8 bins (`0..=7`).
fn quantize_angle_bin(gx: i32, gy: i32) -> usize {
    let ax = gx.abs();
    let ay = gy.abs();
    let octant = if ax >= ay {
        if ay * 2 <= ax { 0 } else { 1 }
    } else if ax * 2 <= ay {
        3
    } else {
        2
    };
    if (gx >= 0) == (gy >= 0) {
        octant
    } else {
        (7 - octant) & 7
    }
}

/// Compute similarity score (`0..=1000`) between two templates, tolerating small spatial shifts.
pub fn match_templates(a: &FingerprintTemplate, b: &FingerprintTemplate) -> u16 {
    if a.width != b.width || a.height != b.height || a.minutiae.is_empty() || b.minutiae.is_empty() {
        return 0;
    }

    // 1. Coarse 8x8 orientation grid agreement (up to 400 points).
    let mut grid_score = 0u32;
    for (&ga, &gb) in a.orientation_grid.iter().zip(b.orientation_grid.iter()) {
        let diff = (ga as i32 - gb as i32).abs().min(8 - (ga as i32 - gb as i32).abs());
        match diff {
            0 => grid_score += 400,
            1 => grid_score += 240,
            _ => {}
        }
    }
    let grid_pts = grid_score / (GRID_W * GRID_H) as u32;

    // 2. Shift-tolerant minutiae matching (try small (dx, dy) offsets around 0, up to 600 points).
    let mut best_minutia_pts = 0u32;
    let total_ref = a.minutiae.len().max(b.minutiae.len()) as u32;
    for dy in [-6i32, -3, 0, 3, 6] {
        for dx in [-6i32, -3, 0, 3, 6] {
            let mut matched = 0u32;
            for ma in &a.minutiae {
                let tx = ma.x as i32 + dx;
                let ty = ma.y as i32 + dy;
                let hit = b.minutiae.iter().any(|mb| {
                    mb.kind == ma.kind
                        && (mb.x as i32 - tx).abs() <= 5
                        && (mb.y as i32 - ty).abs() <= 5
                        && circular_diff(mb.angle, ma.angle) <= 40
                });
                if hit {
                    matched += 1;
                }
            }
            let pts = (matched * 600) / total_ref.max(1);
            if pts > best_minutia_pts {
                best_minutia_pts = pts;
            }
        }
    }

    (grid_pts + best_minutia_pts).min(1000) as u16
}

fn circular_diff(a: u8, b: u8) -> u8 {
    let d = a.abs_diff(b);
    d.min(255u8.wrapping_sub(d).saturating_add(1))
}

/// Magic header for serialized biometric template blobs passed to Leeloo keychain sealing.
const TEMPLATE_BLOB_MAGIC: [u8; 5] = *b"SXFP1";

impl FingerprintTemplate {
    /// Encode template into a compact binary blob suitable for Leeloo keychain sealing.
    pub fn to_sealed_payload(&self) -> Vec<u8> {
        let count = self.minutiae.len().min(MAX_MINUTIAE);
        let mut out = Vec::with_capacity(5 + 2 + 2 + 1 + GRID_W * GRID_H + 1 + count * 8);
        out.extend_from_slice(&TEMPLATE_BLOB_MAGIC);
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        out.push(self.quality);
        out.extend_from_slice(&self.orientation_grid);
        out.push(count as u8);
        for m in self.minutiae.iter().take(count) {
            out.extend_from_slice(&m.x.to_le_bytes());
            out.extend_from_slice(&m.y.to_le_bytes());
            out.push(m.angle);
            out.push(match m.kind { MinutiaKind::Ending => 0, MinutiaKind::Bifurcation => 1 });
            out.extend_from_slice(&m.strength.to_le_bytes());
        }
        out
    }

    /// Decode a binary template blob opened from Leeloo keychain.
    pub fn from_sealed_payload(raw: &[u8]) -> Result<Self, FingerprintError> {
        let min_len = 5 + 2 + 2 + 1 + GRID_W * GRID_H + 1;
        if raw.len() < min_len || raw[0..5] != TEMPLATE_BLOB_MAGIC {
            return Err(FingerprintError::MalformedPacket);
        }
        let width = u16::from_le_bytes([raw[5], raw[6]]);
        let height = u16::from_le_bytes([raw[7], raw[8]]);
        let quality = raw[9];
        let mut orientation_grid = [0u8; GRID_W * GRID_H];
        orientation_grid.copy_from_slice(&raw[10..10 + GRID_W * GRID_H]);
        let count = raw[10 + GRID_W * GRID_H] as usize;
        let body = &raw[min_len..];
        if count > MAX_MINUTIAE || body.len() != count * 8 {
            return Err(FingerprintError::MalformedPacket);
        }
        let mut minutiae = Vec::with_capacity(count);
        for chunk in body.chunks_exact(8) {
            let kind = match chunk[5] {
                0 => MinutiaKind::Ending,
                1 => MinutiaKind::Bifurcation,
                _ => return Err(FingerprintError::MalformedPacket),
            };
            minutiae.push(Minutia {
                x: u16::from_le_bytes([chunk[0], chunk[1]]),
                y: u16::from_le_bytes([chunk[2], chunk[3]]),
                angle: chunk[4],
                kind,
                strength: u16::from_le_bytes([chunk[6], chunk[7]]),
            });
        }
        Ok(Self { width, height, quality, orientation_grid, minutiae })
    }
}
