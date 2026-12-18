// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! IPP Everywhere capability negotiation and print-job payload builder.
//!
//! Bridges [`PrinterCaps`], [`PrintOptions`] / [`PageRange`], [`raster`], [`pdf`],
//! and [`ipp::JobOptions`] in `#![no_std]` + `alloc` with zero I/O.

use crate::caps::PrinterCaps;
use crate::ipp::JobOptions;
use crate::pdf;
use crate::raster::{self, Color, Page, PwgOptions};
use crate::spool_queue::{ColorMode, DuplexMode, PageRange};
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobError {
    InvalidCopies,
    EmptyDocument,
    NoSupportedFormat,
    PdfRequiresRasterizer,
    RasterFormatUnsupported,
    PageRangeOutOfBounds,
}

impl fmt::Display for JobError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCopies => write!(f, "copies must be at least 1"),
            Self::EmptyDocument => write!(f, "cannot print an empty document"),
            Self::NoSupportedFormat => write!(f, "printer advertises no usable document format"),
            Self::PdfRequiresRasterizer => write!(f, "printer does not accept PDF; render pages to raster first"),
            Self::RasterFormatUnsupported => write!(f, "printer supports neither image/pwg-raster nor image/urf"),
            Self::PageRangeOutOfBounds => write!(f, "requested page range selects zero pages"),
        }
    }
}

/// Source content passed to [`negotiate_and_build`].
pub enum DocumentInput<'a> {
    Pdf(&'a [u8]),
    Jpeg(&'a [u8]),
    RgbImage { width: u32, height: u32, pixels: &'a [u8] },
    GrayImage { width: u32, height: u32, pixels: &'a [u8] },
    ArgbImage { width: u32, height: u32, pixels: &'a [u32] },
    RasterPages(Vec<Page>),
    PlainText(&'a str),
    Raw { mime: &'a str, bytes: &'a [u8] },
}

/// High-level print request options before capability negotiation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrintRequest {
    pub job_name: String,
    pub copies: u16,
    pub duplex: DuplexMode,
    pub color: ColorMode,
    pub media: Option<String>,
    pub target_dpi: Option<u32>,
    pub page_ranges: Option<Vec<PageRange>>,
    pub quality: Option<i32>,
    pub prefer_create_job: bool,
}

impl PrintRequest {
    pub fn new(job_name: impl Into<String>) -> Self {
        Self {
            job_name: job_name.into(),
            copies: 1,
            ..Default::default()
        }
    }
}

/// Fully negotiated job ready to submit via `Print-Job` or `Create-Job` + `Send-Document`.
#[derive(Clone, Debug)]
pub struct NegotiatedPlan {
    pub format: String,
    pub media: String,
    pub dpi: u32,
    pub sides: Option<String>,
    pub color_mode: Option<String>,
    pub copies: i32,
    pub page_count: usize,
    pub use_create_job: bool,
    pub document: Vec<u8>,
    pub job_options: JobOptions,
}

/// Filter 1-based pages according to optional [`PageRange`] slices.
pub fn filter_pages_by_ranges(pages: Vec<Page>, ranges: Option<&[PageRange]>) -> Result<Vec<Page>, JobError> {
    let Some(ranges) = ranges else {
        return if pages.is_empty() { Err(JobError::EmptyDocument) } else { Ok(pages) };
    };
    let out: Vec<Page> = pages
        .into_iter()
        .enumerate()
        .filter(|(idx, _)| {
            let p = (idx + 1) as u32;
            ranges.iter().any(|r| r.contains(p))
        })
        .map(|(_, p)| p)
        .collect();
    if out.is_empty() {
        Err(JobError::PageRangeOutOfBounds)
    } else {
        Ok(out)
    }
}

/// Fit an image (aspect preserved, centered) inside half-inch margins on `media` at `dpi`.
pub fn image_to_page(
    width: usize,
    height: usize,
    sample_rgb: &dyn Fn(usize, usize) -> (u8, u8, u8),
    media: &str,
    dpi: u32,
    color: Color,
) -> Page {
    let mut p = Page::for_media(media, dpi, color)
        .unwrap_or_else(|| Page::for_media("iso_a4_210x297mm", dpi, color).unwrap());
    if width == 0 || height == 0 {
        return p;
    }
    let margin = (dpi / 2) as usize;
    let aw = (p.width as usize).saturating_sub(2 * margin).max(1);
    let ah = (p.height as usize).saturating_sub(2 * margin).max(1);
    let (num, den) = if aw * height <= ah * width { (aw, width) } else { (ah, height) };
    let (w, h) = ((width * num / den).max(1), (height * num / den).max(1));
    let (x0, y0) = (margin + (aw - w.min(aw)) / 2, margin + (ah - h.min(ah)) / 2);
    let bpp = color.bytes_per_pixel();
    for y in 0..h.min(ah) {
        for x in 0..w.min(aw) {
            let (r, g, b) = sample_rgb((x * den / num).min(width - 1), (y * den / num).min(height - 1));
            let at = ((y0 + y) * p.width as usize + x0 + x) * bpp;
            match color {
                Color::Gray8 => p.pixels[at] = ((r as u32 * 77 + g as u32 * 150 + b as u32 * 29) >> 8) as u8,
                Color::Rgb8 => p.pixels[at..at + 3].copy_from_slice(&[r, g, b]),
            }
        }
    }
    p
}

fn convert_page_color(page: Page, target: Color) -> Page {
    if page.color == target {
        return page;
    }
    let mut pixels = Vec::with_capacity(page.width as usize * page.height as usize * target.bytes_per_pixel());
    match (page.color, target) {
        (Color::Rgb8, Color::Gray8) => {
            for px in page.pixels.chunks_exact(3) {
                let gray = ((px[0] as u32 * 77 + px[1] as u32 * 150 + px[2] as u32 * 29) >> 8) as u8;
                pixels.push(gray);
            }
        }
        (Color::Gray8, Color::Rgb8) => {
            for &g in &page.pixels {
                pixels.extend_from_slice(&[g, g, g]);
            }
        }
        _ => return page,
    }
    Page { width: page.width, height: page.height, dpi: page.dpi, color: target, pixels }
}

fn choose_media(caps: &PrinterCaps, requested: Option<&str>) -> String {
    if let Some(m) = requested {
        if caps.media.is_empty() || caps.media.iter().any(|s| s == m) {
            return m.to_string();
        }
    }
    caps.media_choice().to_string()
}

fn choose_sides(caps: &PrinterCaps, requested: DuplexMode) -> Option<String> {
    let kw = requested.ipp_keyword();
    if caps.sides.is_empty() {
        return if requested == DuplexMode::OneSided { None } else { Some(kw.to_string()) };
    }
    if caps.sides.iter().any(|s| s == kw) {
        Some(kw.to_string())
    } else if requested != DuplexMode::OneSided && caps.duplex() {
        caps.sides.iter().find(|s| s.starts_with("two-sided")).cloned()
    } else if caps.sides.iter().any(|s| s == "one-sided") {
        Some("one-sided".to_string())
    } else {
        caps.sides.first().cloned()
    }
}

fn choose_color_mode(caps: &PrinterCaps, requested: ColorMode) -> (Option<String>, bool) {
    let want_color = match requested {
        ColorMode::Color => caps.color || caps.raster_color() || caps.color_modes.iter().any(|m| m == "color"),
        ColorMode::Monochrome => false,
        ColorMode::Auto => caps.color && caps.raster_color(),
    };
    let kw = match requested {
        ColorMode::Color if want_color => "color",
        ColorMode::Color => "monochrome",
        ColorMode::Monochrome => "monochrome",
        ColorMode::Auto => if want_color { "auto" } else { "monochrome" },
    };
    let mode_attr = if caps.color_modes.is_empty() {
        match requested {
            ColorMode::Auto => None,
            _ => Some(kw.to_string()),
        }
    } else if caps.color_modes.iter().any(|m| m == kw) {
        Some(kw.to_string())
    } else if want_color && caps.color_modes.iter().any(|m| m == "color") {
        Some("color".to_string())
    } else if caps.color_modes.iter().any(|m| m == "monochrome") {
        Some("monochrome".to_string())
    } else {
        caps.color_modes.first().cloned()
    };
    (mode_attr, want_color && caps.raster_color())
}

fn encode_raster_pages(pages: Vec<Page>, format: &str, media: &str, sides: Option<&str>, quality: Option<i32>) -> Vec<u8> {
    let duplex = sides.is_some_and(|s| s.starts_with("two-sided"));
    let tumble = sides == Some("two-sided-short-edge");
    let q = quality.unwrap_or(0).max(0) as u32;
    if format.eq_ignore_ascii_case("image/urf") {
        raster::urf_document(&pages, duplex, q.min(255) as u8)
    } else {
        raster::pwg_document(
            &pages,
            &PwgOptions { media: media.to_string(), duplex, tumble, quality: q },
        )
    }
}

/// Negotiate printer capabilities and produce a wire-ready IPP job payload and [`JobOptions`].
pub fn negotiate_and_build(
    caps: &PrinterCaps,
    input: DocumentInput<'_>,
    req: &PrintRequest,
) -> Result<NegotiatedPlan, JobError> {
    if req.copies == 0 {
        return Err(JobError::InvalidCopies);
    }
    let copies = i32::from(req.copies).min(caps.copies_max.max(1));
    let media = choose_media(caps, req.media.as_deref());
    let sides = choose_sides(caps, req.duplex);
    let (color_mode, use_rgb_raster) = choose_color_mode(caps, req.color);
    let page_color = if use_rgb_raster { Color::Rgb8 } else { Color::Gray8 };
    let dpi = caps.raster_dpi_for(req.target_dpi);

    let (format, document, page_count, resolved_dpi) = match input {
        DocumentInput::Raw { mime, bytes } => {
            if bytes.is_empty() { return Err(JobError::EmptyDocument); }
            (mime.to_string(), bytes.to_vec(), 0, dpi)
        }
        DocumentInput::Pdf(bytes) => {
            if bytes.is_empty() { return Err(JobError::EmptyDocument); }
            let fmt = ["application/pdf", "application/octet-stream"]
                .into_iter()
                .find(|f| caps.formats.is_empty() || caps.supports(f))
                .ok_or(JobError::PdfRequiresRasterizer)?;
            (fmt.to_string(), bytes.to_vec(), 0, dpi)
        }
        DocumentInput::Jpeg(bytes) => {
            if bytes.is_empty() { return Err(JobError::EmptyDocument); }
            if !caps.supports("image/jpeg") {
                return Err(JobError::NoSupportedFormat);
            }
            ("image/jpeg".to_string(), bytes.to_vec(), 1, dpi)
        }
        DocumentInput::RgbImage { width, height, pixels } => {
            let need = width as usize * height as usize * 3;
            if width == 0 || height == 0 || pixels.len() < need {
                return Err(JobError::EmptyDocument);
            }
            let rf = caps.raster_format().ok_or(JobError::RasterFormatUnsupported)?;
            let page = image_to_page(
                width as usize,
                height as usize,
                &|x, y| {
                    let i = (y * width as usize + x) * 3;
                    (pixels[i], pixels[i + 1], pixels[i + 2])
                },
                &media,
                dpi,
                page_color,
            );
            let doc = encode_raster_pages(vec![page], rf, &media, sides.as_deref(), req.quality);
            (rf.to_string(), doc, 1, dpi)
        }
        DocumentInput::GrayImage { width, height, pixels } => {
            let need = width as usize * height as usize;
            if width == 0 || height == 0 || pixels.len() < need {
                return Err(JobError::EmptyDocument);
            }
            let rf = caps.raster_format().ok_or(JobError::RasterFormatUnsupported)?;
            let page = image_to_page(
                width as usize,
                height as usize,
                &|x, y| {
                    let g = pixels[y * width as usize + x];
                    (g, g, g)
                },
                &media,
                dpi,
                page_color,
            );
            let doc = encode_raster_pages(vec![page], rf, &media, sides.as_deref(), req.quality);
            (rf.to_string(), doc, 1, dpi)
        }
        DocumentInput::ArgbImage { width, height, pixels } => {
            let need = width as usize * height as usize;
            if width == 0 || height == 0 || pixels.len() < need {
                return Err(JobError::EmptyDocument);
            }
            let rf = caps.raster_format().ok_or(JobError::RasterFormatUnsupported)?;
            let page = image_to_page(
                width as usize,
                height as usize,
                &|x, y| {
                    let v = pixels[y * width as usize + x];
                    ((v >> 16) as u8, (v >> 8) as u8, v as u8)
                },
                &media,
                dpi,
                page_color,
            );
            let doc = encode_raster_pages(vec![page], rf, &media, sides.as_deref(), req.quality);
            (rf.to_string(), doc, 1, dpi)
        }
        DocumentInput::RasterPages(pages) => {
            let rf = caps.raster_format().ok_or(JobError::RasterFormatUnsupported)?;
            let filtered = filter_pages_by_ranges(pages, req.page_ranges.as_deref())?;
            let normalized: Vec<Page> = filtered.into_iter().map(|p| convert_page_color(p, page_color)).collect();
            let used_dpi = normalized.first().map(|p| p.dpi).unwrap_or(dpi);
            let count = normalized.len();
            let doc = encode_raster_pages(normalized, rf, &media, sides.as_deref(), req.quality);
            (rf.to_string(), doc, count, used_dpi)
        }
        DocumentInput::PlainText(text) => {
            if caps.supports("application/pdf") {
                ("application/pdf".to_string(), pdf::text_to_pdf(text, &media), 0, dpi)
            } else if caps.supports("text/plain") {
                ("text/plain".to_string(), text.as_bytes().to_vec(), 0, dpi)
            } else if let Some(rf) = caps.raster_format() {
                // Minimal white fallback when no external font rasterizer is supplied.
                let page = Page::for_media(&media, dpi, Color::Gray8)
                    .unwrap_or_else(|| Page::blank(620, 877, dpi, Color::Gray8));
                let doc = encode_raster_pages(vec![page], rf, &media, sides.as_deref(), req.quality);
                (rf.to_string(), doc, 1, dpi)
            } else {
                return Err(JobError::NoSupportedFormat);
            }
        }
    };

    let ipp_ranges = if format == "application/pdf" || format == "application/octet-stream" {
        req.page_ranges.as_ref().map(|r| r.iter().map(|p| (p.start as i32, p.end as i32)).collect())
    } else {
        None
    };

    let use_create_job = (req.prefer_create_job && caps.supports_create_job())
        || (!caps.supports_print_job() && caps.supports_create_job());

    let job_options = JobOptions {
        job_name: if req.job_name.is_empty() { "needle-job".to_string() } else { req.job_name.clone() },
        format: format.clone(),
        copies: Some(copies),
        sides: sides.clone(),
        color_mode: color_mode.clone(),
        media: Some(media.clone()),
        resolution: if format == "image/pwg-raster" || format == "image/urf" {
            Some((resolved_dpi as i32, resolved_dpi as i32))
        } else {
            None
        },
        page_ranges: ipp_ranges,
        quality: req.quality,
    };

    Ok(NegotiatedPlan {
        format,
        media,
        dpi: resolved_dpi,
        sides,
        color_mode,
        copies,
        page_count,
        use_create_job,
        document,
        job_options,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipp;
    use crate::spool_queue::parse_page_ranges;

    fn sample_caps(formats: &[&str], ops: &[i32]) -> PrinterCaps {
        PrinterCaps {
            name: "office-mfp".into(),
            formats: formats.iter().map(|s| s.to_string()).collect(),
            media: vec!["iso_a4_210x297mm".into(), "na_letter_8.5x11in".into()],
            media_default: "iso_a4_210x297mm".into(),
            sides: vec!["one-sided".into(), "two-sided-long-edge".into()],
            color_modes: vec!["monochrome".into(), "color".into()],
            color: true,
            raster_resolutions: vec![(150, 150), (300, 300)],
            raster_types: vec!["sgray_8".into(), "srgb_8".into()],
            copies_max: 10,
            operations: ops.to_vec(),
            ..Default::default()
        }
    }

    #[test]
    fn negotiates_raster_pages_with_page_ranges_and_create_job_fallback() {
        let caps = sample_caps(
            &["image/pwg-raster", "image/urf"],
            &[ipp::op::CREATE_JOB as i32, ipp::op::SEND_DOCUMENT as i32, ipp::op::GET_JOB_ATTRIBUTES as i32],
        );
        let p1 = Page::blank(100, 120, 150, Color::Rgb8);
        let mut p2 = Page::blank(100, 120, 150, Color::Rgb8);
        p2.pixels.fill(12);
        let p3 = Page::blank(100, 120, 150, Color::Rgb8);

        let req = PrintRequest {
            job_name: "report".into(),
            copies: 99, // clamped to copies_max (10)
            duplex: DuplexMode::TwoSidedLongEdge,
            color: ColorMode::Color,
            media: Some("na_letter_8.5x11in".into()),
            target_dpi: Some(150),
            page_ranges: Some(parse_page_ranges("2").unwrap()),
            quality: Some(4),
            prefer_create_job: false,
        };
        let plan = negotiate_and_build(&caps, DocumentInput::RasterPages(vec![p1, p2, p3]), &req).unwrap();
        assert_eq!(plan.format, "image/pwg-raster");
        assert_eq!(plan.copies, 10);
        assert_eq!(plan.media, "na_letter_8.5x11in");
        assert_eq!(plan.sides.as_deref(), Some("two-sided-long-edge"));
        assert_eq!(plan.color_mode.as_deref(), Some("color"));
        assert_eq!(plan.page_count, 1);
        assert!(plan.use_create_job);
        assert!(plan.document.starts_with(b"RaS2"));
    }

    #[test]
    fn pdf_requires_rasterizer_when_printer_only_accepts_pwg() {
        let caps = sample_caps(&["image/pwg-raster"], &[ipp::op::PRINT_JOB as i32]);
        let req = PrintRequest::new("slides.pdf");
        let err = negotiate_and_build(&caps, DocumentInput::Pdf(b"%PDF-1.4\n"), &req).unwrap_err();
        assert_eq!(err, JobError::PdfRequiresRasterizer);
    }

    #[test]
    fn pdf_passes_through_with_page_ranges_when_supported() {
        let caps = sample_caps(&["application/pdf", "image/pwg-raster"], &[ipp::op::PRINT_JOB as i32]);
        let mut req = PrintRequest::new("doc.pdf");
        req.page_ranges = Some(parse_page_ranges("1-2,4").unwrap());
        let plan = negotiate_and_build(&caps, DocumentInput::Pdf(b"%PDF-1.4\n%%EOF\n"), &req).unwrap();
        assert_eq!(plan.format, "application/pdf");
        assert_eq!(plan.job_options.page_ranges, Some(vec![(1, 2), (4, 4)]));
        assert!(!plan.use_create_job);
    }
}
