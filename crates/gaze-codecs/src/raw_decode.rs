//! Full camera RAW decoding through rawler (LGPL-2.1, from the dnglab
//! project; LGPL is acceptable for SexOS libraries we link, our own code
//! stays GPL-3.0). rawler needs std, so this is behind the `raw` feature.
//!
//! The embedded JPEG preview ([`crate::extract_preview`]) stays the fast
//! default for showing a RAW file; this develops the sensor data itself:
//! black/white levels, demosaic, white balance, the camera's colour matrix
//! to sRGB, the default crop and the sRGB gamma curve.

use alloc::vec::Vec;
use std::panic::{catch_unwind, AssertUnwindSafe};

use rawler::decoders::{RawDecodeParams, WellKnownIFD};
use rawler::imgop::chromatic_adaption::adapt_bradford;
use rawler::imgop::develop::{Intermediate, RawDevelop};
use rawler::imgop::matrix::{multiply, normalize, pseudo_inverse, transform_1d};
use rawler::imgop::sensor::bayer::superpixel::Superpixel3Channel;
use rawler::imgop::sensor::{Demosaic, SensorType};
use rawler::imgop::srgb::srgb_apply_gamma;
use rawler::imgop::xyz::{Illuminant, SRGB_TO_XYZ_D65};
use rawler::pixarray::{Color2D, PixF32};
use rawler::rawimage::RawPhotometricInterpretation;
use rawler::rawsource::RawSource;
use rawler::tags::TiffCommonTag;
use rawler::RawImage;

use crate::tiff::Tiff;
use crate::{admit, Error, Exif};
use sex_image::{Image, Limits};

/// How large a developed RAW comes out.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RawSize {
    /// Each 2x2 Bayer cell becomes one pixel ("superpixel"): half the width
    /// and height, no interpolation, several times faster. Sensors that are
    /// not RGB Bayer (X-Trans, four-colour) are developed at full size and
    /// then halved.
    Half,
    /// Full sensor resolution, demosaiced with rawler's PPG interpolation.
    Full,
}

/// Develops a camera RAW file into sex-image's pixel layout, in sRGB.
/// EXIF orientation is not applied (see [`crate::decode_with`], which does).
/// `limits` bound the sensor size before any pixel memory is reserved.
///
/// rawler can panic on malformed files; on a host (unwinding) build that
/// panic is caught and returned as [`Error::Raw`].
pub fn decode_raw(bytes: &[u8], limits: &Limits, size: RawSize) -> Result<Image, Error> {
    if bytes.len() > limits.max_input_bytes {
        return Err(Error::InputTooLarge);
    }
    catch_unwind(AssertUnwindSafe(|| develop(bytes, limits, size))).unwrap_or(Err(Error::Raw))
}

/// The orientation (1 to 8) rawler read from the RAW file, if any.
pub fn raw_orientation(bytes: &[u8]) -> Option<u8> {
    raw_orientation_with_limit(bytes, Limits::PHOTO.max_input_bytes)
}

pub(crate) fn raw_orientation_with_limit(bytes: &[u8], max_input_bytes: usize) -> Option<u8> {
    if bytes.len() > max_input_bytes {
        return None;
    }
    if let Some(o) = Exif::read(bytes).and_then(|e| e.orientation) {
        return Some(o);
    }
    catch_unwind(AssertUnwindSafe(|| {
        let src = RawSource::new_from_slice(bytes);
        let dec = rawler::get_decoder(&src).ok()?;
        let meta = dec.raw_metadata(&src, &RawDecodeParams::default()).ok()?;
        meta.exif.orientation.filter(|&o| (1..=8).contains(&o)).map(|o| o as u8)
    }))
    .ok()
    .flatten()
}

fn load(bytes: &[u8]) -> Result<RawImage, Error> {
    let src = RawSource::new_from_slice(bytes);
    rawler::decode(&src, &RawDecodeParams::default()).map_err(|_| Error::Raw)
}

fn admit_raw_dims(limits: &Limits, w: usize, h: usize, cpp: usize) -> Result<(), Error> {
    if cpp == 0 {
        return Err(Error::Raw);
    }
    admit(limits, w, h)?;
    w.checked_mul(cpp).and_then(|row| row.checked_mul(h)).ok_or(Error::TooLarge)?;
    Ok(())
}

/// Validates RAW container dimensions and sample counts against `limits`
/// before calling `rawler::decode` (which allocates the full sensor buffer).
fn precheck_raw_limits(bytes: &[u8], limits: &Limits) -> Result<(), Error> {
    precheck_tiff_raw(bytes, limits)?;
    precheck_cr3_raw(bytes, limits)?;
    precheck_raf_raw(bytes, limits)?;
    precheck_x3f_raw(bytes, limits)?;
    precheck_mrw_raw(bytes, limits)?;

    let src = RawSource::new_from_slice(bytes);
    if let Ok(dec) = rawler::get_decoder(&src) {
        if let Ok(Some(raw_ifd)) = dec.ifd(WellKnownIFD::Raw) {
            if let (Some(w), Some(h)) = (raw_ifd.get_entry(TiffCommonTag::ImageWidth), raw_ifd.get_entry(TiffCommonTag::ImageLength)) {
                let cpp = raw_ifd.get_entry(TiffCommonTag::SamplesPerPixel).map_or(1, |e| e.force_usize(0));
                admit_raw_dims(limits, w.force_usize(0), h.force_usize(0), cpp)?;
            }
        }
    }
    Ok(())
}

fn precheck_tiff_raw(bytes: &[u8], limits: &Limits) -> Result<(), Error> {
    const NEW_SUBFILE_TYPE: u16 = 0x00fe;
    const IMAGE_WIDTH: u16 = 0x0100;
    const IMAGE_LENGTH: u16 = 0x0101;
    const STRIP_OFFSETS: u16 = 0x0111;
    const SAMPLES_PER_PIXEL: u16 = 0x0115;
    const EXIF_IFD: u16 = 0x8769;
    const PIXEL_X: u16 = 0xa002;
    const PIXEL_Y: u16 = 0xa003;
    const PANA_WIDTH: u16 = 0x0002;
    const PANA_LENGTH: u16 = 0x0003;

    let Some(t) = Tiff::parse(bytes) else {
        return Ok(());
    };
    let is_rw2 = t.u16_at(2) == Some(0x0055);
    let is_cr2 = bytes.get(8..10) == Some(b"CR");
    let mut err: Option<Error> = None;
    let mut saw_full = false;
    let mut reduced_candidate: Option<(usize, usize, usize)> = None;

    t.walk_ifds(|ifd| {
        if err.is_some() {
            return;
        }
        if let Some(exif) = ifd.sub(EXIF_IFD, 0) {
            if let (Some(px), Some(py)) = (exif.uint(PIXEL_X), exif.uint(PIXEL_Y)) {
                if let Err(e) = admit(limits, px as usize, py as usize) {
                    err = Some(e);
                    return;
                }
            }
        }
        if is_rw2 {
            if let (Some(w), Some(h)) = (ifd.uint(PANA_WIDTH), ifd.uint(PANA_LENGTH)) {
                let cpp = ifd.uint(SAMPLES_PER_PIXEL).unwrap_or(1) as usize;
                saw_full = true;
                if let Err(e) = admit_raw_dims(limits, w as usize, h as usize, cpp) {
                    err = Some(e);
                    return;
                }
            }
        }
        if is_cr2 {
            if let Some(off) = ifd.uint(STRIP_OFFSETS) {
                if let Some(slice) = bytes.get(off as usize..) {
                    if let Some((w, h, cps, super_h)) = ljpeg_sof3_dimensions(slice) {
                        let cpp = if super_h == 2 { 3 } else { 1 };
                        let Some(sample_w) = w.checked_mul(cps) else {
                            err = Some(Error::TooLarge);
                            return;
                        };
                        let pixel_w = (sample_w / cpp).max(1);
                        saw_full = true;
                        if let Err(e) = admit_raw_dims(limits, pixel_w, h, cpp) {
                            err = Some(e);
                            return;
                        }
                    }
                }
            }
        }
        if let (Some(w), Some(h)) = (ifd.uint(IMAGE_WIDTH), ifd.uint(IMAGE_LENGTH)) {
            let cpp = ifd.uint(SAMPLES_PER_PIXEL).unwrap_or(1) as usize;
            let reduced = ifd.uint(NEW_SUBFILE_TYPE).is_some_and(|v| v & 1 != 0);
            if !reduced {
                saw_full = true;
                if let Err(e) = admit_raw_dims(limits, w as usize, h as usize, cpp) {
                    err = Some(e);
                }
            } else {
                let replace = reduced_candidate.map_or(true, |(rw, rh, _)| (w as u64) * (h as u64) > (rw as u64) * (rh as u64));
                if replace {
                    reduced_candidate = Some((w as usize, h as usize, cpp));
                }
            }
        }
    });
    if let Some(e) = err {
        return Err(e);
    }
    if !saw_full {
        if let Some((w, h, cpp)) = reduced_candidate {
            admit_raw_dims(limits, w, h, cpp)?;
        }
    }
    Ok(())
}

fn ljpeg_sof3_dimensions(j: &[u8]) -> Option<(usize, usize, usize, usize)> {
    if !j.starts_with(&[0xff, 0xd8]) {
        return None;
    }
    let mut i = 2usize;
    loop {
        while j.get(i) == Some(&0xff) && j.get(i + 1) == Some(&0xff) {
            i += 1;
        }
        if *j.get(i)? != 0xff {
            return None;
        }
        let m = *j.get(i + 1)?;
        if (0xd0..=0xd7).contains(&m) || m == 0x01 {
            i = i.checked_add(2)?;
            continue;
        }
        if m == 0xda || m == 0xd9 {
            return None;
        }
        let len = u16::from_be_bytes([*j.get(i + 2)?, *j.get(i + 3)?]) as usize;
        if len < 2 {
            return None;
        }
        if m == 0xc3 {
            let s = j.get(i + 4..i + 12)?;
            let h = u16::from_be_bytes([s[1], s[2]]) as usize;
            let w = u16::from_be_bytes([s[3], s[4]]) as usize;
            let cps = s[5] as usize;
            let super_h = (s[7] >> 4) as usize;
            return (w > 0 && h > 0 && cps > 0).then_some((w, h, cps, super_h));
        }
        i = i.checked_add(2 + len)?;
    }
}

fn be_u16(b: &[u8], off: usize) -> Option<u16> {
    let s = b.get(off..off.checked_add(2)?)?;
    Some(u16::from_be_bytes([s[0], s[1]]))
}

fn be_u32(b: &[u8], off: usize) -> Option<u32> {
    let s = b.get(off..off.checked_add(4)?)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn isobmff_boxes(mut data: &[u8], mut f: impl FnMut(&[u8; 4], &[u8]) -> Result<(), Error>) -> Result<(), Error> {
    while data.len() >= 8 {
        let size32 = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as u64;
        let kind: [u8; 4] = [data[4], data[5], data[6], data[7]];
        let (hdr, size) = match size32 {
            0 => (8usize, data.len()),
            1 => {
                let Some(ext) = data.get(8..16) else { break };
                let s = u64::from_be_bytes(ext.try_into().unwrap_or([0; 8]));
                let Ok(s) = usize::try_from(s) else { break };
                (16usize, s)
            }
            s => (8usize, s as usize),
        };
        if size < hdr || size > data.len() {
            break;
        }
        f(&kind, &data[hdr..size])?;
        data = &data[size..];
    }
    Ok(())
}

fn precheck_cr3_raw(bytes: &[u8], limits: &Limits) -> Result<(), Error> {
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
        return Ok(());
    }
    isobmff_boxes(bytes, |kind, body| {
        if kind != b"moov" {
            return Ok(());
        }
        isobmff_boxes(body, |k, b| {
            if k != b"trak" {
                return Ok(());
            }
            isobmff_boxes(b, |k, b| {
                if k != b"mdia" {
                    return Ok(());
                }
                isobmff_boxes(b, |k, b| {
                    if k != b"minf" {
                        return Ok(());
                    }
                    isobmff_boxes(b, |k, b| {
                        if k != b"stbl" {
                            return Ok(());
                        }
                        isobmff_boxes(b, |k, b| {
                            if k != b"stsd" || b.len() < 8 {
                                return Ok(());
                            }
                            isobmff_boxes(&b[8..], |k, entry| {
                                if k != b"CRAW" {
                                    return Ok(());
                                }
                                if let (Some(w), Some(h)) = (be_u16(entry, 24), be_u16(entry, 26)) {
                                    admit(limits, w as usize, h as usize)?;
                                }
                                if let Some(sub) = entry.get(78..) {
                                    isobmff_boxes(sub, |sk, sb| {
                                        if sk == b"CMP1" {
                                            if let (Some(w), Some(h)) = (be_u32(sb, 8), be_u32(sb, 12)) {
                                                admit(limits, w as usize, h as usize)?;
                                            }
                                        }
                                        Ok(())
                                    })?;
                                }
                                Ok(())
                            })
                        })
                    })
                })
            })
        })
    })
}

fn precheck_raf_raw(bytes: &[u8], limits: &Limits) -> Result<(), Error> {
    if !bytes.starts_with(b"FUJIFILMCCD-RAW ") {
        return Ok(());
    }
    if let Some(raf_off) = be_u32(bytes, 92).map(|v| v as usize) {
        if let Some(count) = be_u32(bytes, raf_off).map(|v| (v as usize).min(4096)) {
            let mut pos = raf_off.saturating_add(4);
            for _ in 0..count {
                let (Some(tag), Some(len)) = (be_u16(bytes, pos), be_u16(bytes, pos.saturating_add(2))) else {
                    break;
                };
                let data_off = pos.saturating_add(4);
                let Some(end) = data_off.checked_add(len as usize) else {
                    break;
                };
                if end > bytes.len() {
                    break;
                }
                if (tag == 0x0100 || tag == 0x0111) && len >= 4 {
                    if let (Some(h), Some(w)) = (be_u16(bytes, data_off), be_u16(bytes, data_off + 2)) {
                        admit(limits, w as usize, h as usize)?;
                    }
                }
                pos = end;
            }
        }
    }
    if let Some(ifd_off) = be_u32(bytes, 100).map(|v| v as usize) {
        if let Some(slice) = bytes.get(ifd_off..) {
            if let Some(t) = Tiff::parse(slice) {
                let mut err: Option<Error> = None;
                let mut check_fuji = |ifd: crate::tiff::Ifd<'_>| {
                    if err.is_some() {
                        return;
                    }
                    if let (Some(w), Some(h)) = (ifd.uint(0xf001), ifd.uint(0xf002)) {
                        if let Err(e) = admit(limits, w as usize, h as usize) {
                            err = Some(e);
                        }
                    }
                };
                t.walk_ifds(|ifd| {
                    check_fuji(ifd);
                    if let Some(fuji) = ifd.sub(0xf000, 0) {
                        check_fuji(fuji);
                    }
                });
                if let Some(e) = err {
                    return Err(e);
                }
                precheck_tiff_raw(slice, limits)?;
            }
        }
    }
    Ok(())
}

fn precheck_x3f_raw(bytes: &[u8], limits: &Limits) -> Result<(), Error> {
    if !bytes.starts_with(b"FOVb") || bytes.len() < 36 {
        return Ok(());
    }
    let w = u32::from_le_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]) as usize;
    let h = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]) as usize;
    admit(limits, w, h)?;
    Ok(())
}

fn precheck_mrw_raw(bytes: &[u8], limits: &Limits) -> Result<(), Error> {
    if !bytes.starts_with(b"\x00MRM") {
        return Ok(());
    }
    let Some(data_off) = be_u32(bytes, 4).map(|v| (v as usize).saturating_add(8).min(bytes.len())) else {
        return Ok(());
    };
    let mut pos = 8usize;
    while pos.saturating_add(8) <= data_off {
        let tag = &bytes[pos..pos + 4];
        let Some(len) = be_u32(bytes, pos + 4).map(|v| v as usize) else {
            break;
        };
        let payload = pos + 8;
        let Some(end) = payload.checked_add(len) else {
            break;
        };
        if end > data_off {
            break;
        }
        if tag == b"\x00PRD" && len >= 12 {
            if let (Some(h), Some(w)) = (be_u16(bytes, payload + 8), be_u16(bytes, payload + 10)) {
                admit(limits, w as usize, h as usize)?;
            }
        }
        pos = end;
    }
    Ok(())
}

fn develop(bytes: &[u8], limits: &Limits, size: RawSize) -> Result<Image, Error> {
    if bytes.len() > limits.max_input_bytes {
        return Err(Error::InputTooLarge);
    }
    precheck_raw_limits(bytes, limits)?;
    let mut raw = load(bytes)?;
    // RawImage::width is already pixel width (raw.data holds width * height * cpp).
    admit_raw_dims(limits, raw.width, raw.height, raw.cpp)?;
    let bayer = matches!(&raw.photometric,
        RawPhotometricInterpretation::Cfa(c) if raw.cpp == 1 && c.cfa.is_rgb() && c.sensor == SensorType::Bayer && c.colors.plane_count() == 3);
    match size {
        RawSize::Half if bayer => half_bayer(&mut raw, limits),
        RawSize::Half => {
            let full_img = full(&raw, limits)?;
            let tw = (raw.width / 2).max(1);
            let th = (raw.height / 2).max(1);
            Ok(full_img.fit_within(tw, th)?)
        }
        RawSize::Full => full(&raw, limits),
    }
}

fn full(raw: &RawImage, limits: &Limits) -> Result<Image, Error> {
    match RawDevelop::default().develop_intermediate(raw).map_err(|_| Error::Raw)? {
        Intermediate::ThreeColor(c) => {
            admit(limits, c.width, c.height)?;
            to_image(&c.data, c.width, c.height, |p| p)
        }
        Intermediate::Monochrome(m) => {
            admit(limits, m.width, m.height)?;
            to_image(&m.data, m.width, m.height, |v| [v, v, v])
        }
        Intermediate::FourColor(_) => Err(Error::Unsupported),
    }
}

/// rawler's develop pipeline, with the superpixel debayer in place of PPG.
fn half_bayer(raw: &mut RawImage, limits: &Limits) -> Result<Image, Error> {
    let RawPhotometricInterpretation::Cfa(config) = raw.photometric.clone() else {
        return Err(Error::Raw);
    };
    raw.apply_scaling().map_err(|_| Error::Raw)?;
    let expected = raw.width.checked_mul(raw.height).ok_or(Error::TooLarge)?;
    let data = raw.data.as_f32().into_owned();
    if data.len() != expected {
        return Err(Error::Raw);
    }
    let pixels = PixF32::new_with(data, raw.width, raw.height);
    let roi = raw.active_area.unwrap_or(pixels.rect());
    if roi.d.w < 2
        || roi.d.h < 2
        || roi.p.x.checked_add(roi.d.w).is_none_or(|end| end > raw.width)
        || roi.p.y.checked_add(roi.d.h).is_none_or(|end| end > raw.height)
    {
        return Err(Error::Raw);
    }
    let mut rgb: Color2D<f32, 3> = Superpixel3Channel::new().demosaic(&pixels, &config.cfa, &config.colors, roi);

    // White balance and camera colour to linear sRGB.
    let cam2rgb = cam_to_srgb(raw);
    let wb = if raw.wb_coeffs[0].is_nan() { [1.0; 4] } else { raw.wb_coeffs };
    for p in rgb.data.iter_mut() {
        let (r, g, b) = (p[0] * wb[0], p[1] * wb[1], p[2] * wb[2]);
        *p = [0, 1, 2].map(|i| cam2rgb[i][0] * r + cam2rgb[i][1] * g + cam2rgb[i][2] * b);
    }

    // Default crop, relative to the active area and halved.
    if let Some(mut crop) = raw.crop_area.or(raw.active_area) {
        if let Some(active) = &raw.active_area {
            if crop.p.x >= active.p.x && crop.p.y >= active.p.y && crop.d.w <= active.d.w && crop.d.h <= active.d.h {
                crop = crop.adapt(active);
            }
        }
        crop.scale(0.5);
        let fits = crop.p.x.checked_add(crop.d.w).is_some_and(|x| x <= rgb.width)
            && crop.p.y.checked_add(crop.d.h).is_some_and(|y| y <= rgb.height)
            && crop.d.w > 0
            && crop.d.h > 0;
        if fits && crop.d != rgb.dim() {
            rgb = rgb.crop(crop);
        }
    }
    admit(limits, rgb.width, rgb.height)?;
    to_image(&rgb.data, rgb.width, rgb.height, |[r, g, b]| [r, g, b].map(srgb_apply_gamma))
}

/// The camera-RGB to linear-sRGB matrix from the RAW's colour matrix
/// (XYZ to camera), preferring its D65 one; identity when it has none.
fn cam_to_srgb(raw: &RawImage) -> [[f32; 3]; 3] {
    const IDENTITY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let order = [
        Illuminant::D65,
        Illuminant::A,
        Illuminant::B,
        Illuminant::C,
        Illuminant::D50,
        Illuminant::D55,
        Illuminant::D75,
        Illuminant::Daylight,
        Illuminant::Flash,
    ];
    let Some((illu, flat)) = raw.color_matrix_find_first(order) else { return IDENTITY };
    let Some(m) = flat.get(..9).and_then(transform_1d::<3, 3>) else { return IDENTITY };
    let xyz2cam = if illu == Illuminant::D65 { m } else { adapt_bradford(&illu, &Illuminant::D65, &m) };
    let rgb2cam = normalize(multiply(&xyz2cam, &SRGB_TO_XYZ_D65));
    pseudo_inverse(rgb2cam)
}

fn to_image<T: Copy>(data: &[T], width: usize, height: usize, f: impl Fn(T) -> [f32; 3]) -> Result<Image, Error> {
    let n = width.checked_mul(height).ok_or(Error::TooLarge)?;
    if data.len() < n {
        return Err(Error::Raw);
    }
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(n).map_err(|_| Error::OutOfMemory)?;
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    for &p in &data[..n] {
        let [r, g, b] = f(p);
        pixels.push(0xff00_0000 | q(r) << 16 | q(g) << 8 | q(b));
    }
    Ok(Image { width, height, pixels })
}
