//! JPEG XL through jxl-oxide (MIT OR Apache-2.0). jxl-oxide needs std (it
//! reads through `std::io` and uses std collections), so this module is
//! behind the `jxl` feature, which turns `std` on.

use alloc::vec::Vec;

use jxl_oxide::{AllocTracker, InitializeResult, JxlImage, PixelFormat};

use crate::{admit, Error};
use sex_image::{Image, Limits};

/// The size of a JPEG XL picture as shown (its orientation already applied).
pub fn jxl_dimensions(bytes: &[u8]) -> Result<(usize, usize), Error> {
    let (image, _) = init_jxl(bytes, Limits::PHOTO.max_input_bytes, 4 << 20)?;
    Ok((image.width() as usize, image.height() as usize))
}

fn init_jxl(bytes: &[u8], max_input_bytes: usize, alloc_limit: usize) -> Result<(JxlImage, usize), Error> {
    if bytes.len() > max_input_bytes {
        return Err(Error::InputTooLarge);
    }
    let mut uninit = JxlImage::builder()
        .alloc_tracker(AllocTracker::with_limit(alloc_limit))
        .build_uninit();
    let mut offset = 0usize;
    let mut chunk = 4096usize;
    loop {
        if offset >= bytes.len() {
            return Err(Error::Jxl);
        }
        let end = offset.saturating_add(chunk).min(bytes.len());
        let consumed = uninit.feed_bytes(&bytes[offset..end]).map_err(|_| Error::Jxl)?;
        offset += consumed;
        match uninit.try_init().map_err(|_| Error::Jxl)? {
            InitializeResult::NeedMoreData(next) => {
                uninit = next;
                if consumed == 0 {
                    if end == bytes.len() {
                        return Err(Error::Jxl);
                    }
                    chunk = chunk.saturating_mul(2);
                } else {
                    chunk = 4096;
                }
            }
            InitializeResult::Initialized(image) => return Ok((image, offset)),
        }
    }
}

/// Decodes the first frame of a JPEG XL file (bare codestream or container)
/// into sex-image's pixel layout. The orientation in the JPEG XL header is
/// applied by the decoder; do not apply EXIF orientation again.
pub fn decode_jxl(bytes: &[u8], limits: &Limits) -> Result<Image, Error> {
    let alloc_limit = limits.max_pixels.saturating_mul(64).max(4 << 20);
    let (mut image, mut offset) = init_jxl(bytes, limits.max_input_bytes, alloc_limit)?;
    let (w, h) = (image.width() as usize, image.height() as usize);
    let pixels = admit(limits, w, h)?;
    let format = image.pixel_format();
    if matches!(format, PixelFormat::Cmyk | PixelFormat::Cmyka) {
        return Err(Error::Unsupported);
    }
    let mut chunk = 4096usize;
    while !image.is_loading_done() && offset < bytes.len() {
        let end = offset.saturating_add(chunk).min(bytes.len());
        let consumed = image.feed_bytes(&bytes[offset..end]).map_err(|_| Error::Jxl)?;
        offset += consumed;
        if consumed == 0 {
            if end == bytes.len() {
                break;
            }
            chunk = chunk.saturating_mul(2);
        } else {
            chunk = 4096;
        }
    }
    image.finalize().map_err(|_| Error::Jxl)?;
    let render = image.render_frame(0).map_err(|_| Error::Jxl)?;
    let mut stream = render.stream();
    let channels = stream.channels() as usize;
    if stream.width() as usize != w || stream.height() as usize != h || !(1..=4).contains(&channels) {
        return Err(Error::Jxl);
    }
    let total_samples = pixels.checked_mul(channels).ok_or(Error::TooLarge)?;
    let mut samples = Vec::new();
    samples.try_reserve_exact(total_samples).map_err(|_| Error::OutOfMemory)?;
    samples.resize(total_samples, 0u8);
    stream.write_to_buffer(&mut samples);
    let mut out = Vec::new();
    out.try_reserve_exact(pixels).map_err(|_| Error::OutOfMemory)?;
    out.extend(samples.chunks_exact(channels).map(|s| {
        let (r, g, b, a) = match channels {
            1 => (s[0], s[0], s[0], 255),
            2 => (s[0], s[0], s[0], s[1]),
            3 => (s[0], s[1], s[2], 255),
            _ => (s[0], s[1], s[2], s[3]),
        };
        u32::from_be_bytes([a, r, g, b])
    }));
    Ok(Image { width: w, height: h, pixels: out })
}
