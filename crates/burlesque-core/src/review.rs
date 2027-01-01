// SPDX-License-Identifier: GPL-3.0-only
//! Headless Deck Lint & Accessibility Review (`review_deck`).
//!
//! Checks:
//! - Slide bounds overflow (elements extending outside canvas or invalid non-positive size)
//! - Low text/background WCAG 2.1 contrast ratio (< 4.5:1 normal text, < 3.0:1 large text)
//! - Empty placeholders (empty TextBox / CodeBlock / Table or empty non-Blank slide)
//! - Missing or undecodable images (`ImageElement` without valid decoded image data)

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use sex_canvas::{Canvas, Color, Rect};
use sex_font::Weight;

use crate::deck::Deck;
use crate::elements::{Background, SlideElement};
use crate::layout::SlideLayout;
use crate::render::{div_255_round, draw_text_run};

/// Severity level of a deck review issue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IssueSeverity {
    Info,
    Warning,
    Error,
}

impl IssueSeverity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Info => "info",
            Self::Warning => "warning",
            Self::Error => "error",
        }
    }
}

/// Specific lint check that flagged an issue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReviewIssueKind {
    BoundsOverflow,
    LowContrast,
    EmptyPlaceholder,
    MissingImage,
    EmptyDeck,
}

impl ReviewIssueKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BoundsOverflow => "bounds_overflow",
            Self::LowContrast => "low_contrast",
            Self::EmptyPlaceholder => "empty_placeholder",
            Self::MissingImage => "missing_image",
            Self::EmptyDeck => "empty_deck",
        }
    }
}

/// Single diagnostic produced by [`review_deck`].
#[derive(Clone, Debug, PartialEq)]
pub struct ReviewIssue {
    pub severity: IssueSeverity,
    pub kind: ReviewIssueKind,
    pub slide_index: usize,
    pub element_index: Option<usize>,
    pub message: String,
    pub contrast_ratio: Option<f32>,
}

/// Aggregated deck review report.
#[derive(Clone, Debug, PartialEq)]
pub struct ReviewReport {
    pub slide_count: usize,
    pub error_count: usize,
    pub warning_count: usize,
    pub info_count: usize,
    pub issues: Vec<ReviewIssue>,
}

impl ReviewReport {
    pub fn is_clean(&self) -> bool {
        self.issues.is_empty()
    }

    pub fn has_errors(&self) -> bool {
        self.error_count > 0
    }

    /// One-line summary suitable for UI toast banners or status lines.
    pub fn summary_line(&self) -> String {
        if self.issues.is_empty() {
            format!("Review OK: {} slide(s), 0 issues", self.slide_count)
        } else if let Some(first) = self.issues.first() {
            format!(
                "Review: {} err, {} warn — S{}: {}",
                self.error_count,
                self.warning_count,
                first.slide_index + 1,
                first.message
            )
        } else {
            format!(
                "Review: {} error(s), {} warning(s)",
                self.error_count, self.warning_count
            )
        }
    }

    /// Serialize this report to deterministic compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"ok\":");
        out.push_str(if self.issues.is_empty() { "true" } else { "false" });
        out.push_str(&format!(
            ",\"slide_count\":{},\"error_count\":{},\"warning_count\":{},\"info_count\":{},\"issues\":[",
            self.slide_count, self.error_count, self.warning_count, self.info_count
        ));
        for (i, issue) in self.issues.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"severity\":\"");
            out.push_str(issue.severity.as_str());
            out.push_str("\",\"kind\":\"");
            out.push_str(issue.kind.as_str());
            out.push_str(&format!("\",\"slide_index\":{},\"element_index\":", issue.slide_index));
            match issue.element_index {
                Some(ei) => out.push_str(&format!("{}", ei)),
                None => out.push_str("null"),
            }
            out.push_str(",\"contrast_ratio\":");
            match issue.contrast_ratio {
                Some(cr) => out.push_str(&format!("{:.2}", cr)),
                None => out.push_str("null"),
            }
            out.push_str(",\"message\":");
            write_escaped_json_str(&issue.message, &mut out);
            out.push('}');
        }
        out.push_str("]}");
        out
    }
}

/// Exact WCAG 2.1 sRGB-to-linear transfer LUT for all 256 8-bit channel values.
/// Eliminates 3x `libm::powf(..., 2.4)` calls per `relative_luminance`.
const SRGB_LINEAR_LUT: [f32; 256] = [
    0.0, 0.000303526991, 0.000607053982, 0.000910580973, 0.00121410796, 0.00151763496, 0.00182116195, 0.00212468882,
    0.00242821593, 0.00273174304, 0.00303526991, 0.00334653584, 0.00367650739, 0.00402471703, 0.00439144205, 0.00477695372,
    0.00518151699, 0.00560539216, 0.00604883349, 0.00651209103, 0.00699541066, 0.00749903219, 0.00802319311, 0.00856812578,
    0.00913405884, 0.00972121768, 0.010329823, 0.0109600946, 0.0116122449, 0.0122864889, 0.0129830325, 0.0137020834,
    0.0144438446, 0.0152085163, 0.0159962941, 0.0168073773, 0.017641956, 0.0185002219, 0.0193823632, 0.0202885643,
    0.0212190114, 0.0221738853, 0.0231533684, 0.024157634, 0.0251868609, 0.0262412224, 0.0273208935, 0.02842604,
    0.0295568351, 0.0307134446, 0.0318960324, 0.0331047662, 0.0343398079, 0.0356013142, 0.0368894525, 0.0382043719,
    0.0395462364, 0.0409151986, 0.0423114114, 0.043735031, 0.045186203, 0.0466650873, 0.0481718257, 0.0497065671,
    0.0512694642, 0.0528606512, 0.0544802807, 0.0561284944, 0.0578054376, 0.0595112443, 0.0612460598, 0.063010022,
    0.0648032725, 0.0666259453, 0.0684781745, 0.0703601018, 0.0722718537, 0.0742135718, 0.0761853904, 0.0781874284,
    0.0802198276, 0.0822827145, 0.0843762159, 0.0865004659, 0.088655591, 0.090841718, 0.0930589661, 0.0953074694,
    0.0975873545, 0.0998987332, 0.10224174, 0.104616493, 0.107023105, 0.109461717, 0.111932434, 0.114435382,
    0.116970673, 0.119538434, 0.122138776, 0.124771819, 0.127437681, 0.130136475, 0.13286832, 0.135633335,
    0.138431624, 0.141263291, 0.144128472, 0.147027269, 0.149959788, 0.152926162, 0.155926466, 0.158960834,
    0.162029386, 0.165132195, 0.168269396, 0.171441108, 0.174647406, 0.177888423, 0.18116425, 0.18447499,
    0.187820777, 0.191201687, 0.194617838, 0.198069319, 0.20155625, 0.205078736, 0.208636865, 0.212230757,
    0.215860531, 0.219526231, 0.223227978, 0.226965904, 0.23074007, 0.23455061, 0.238397598, 0.242281154,
    0.246201351, 0.25015831, 0.254152119, 0.258182883, 0.262250692, 0.266355634, 0.270497829, 0.274677336,
    0.278894305, 0.283148766, 0.287440866, 0.291770667, 0.296138287, 0.300543815, 0.304987341, 0.309468955,
    0.313988745, 0.318546802, 0.323143244, 0.327778131, 0.332451552, 0.337163657, 0.341914445, 0.346704096,
    0.351532638, 0.356400162, 0.361306816, 0.366252631, 0.371237695, 0.376262158, 0.38132605, 0.386429459,
    0.391572505, 0.396755248, 0.401977807, 0.407240242, 0.412542641, 0.417885095, 0.423267692, 0.428690523,
    0.434153676, 0.439657211, 0.445201218, 0.450785816, 0.456411034, 0.462077022, 0.467783809, 0.473531514,
    0.479320198, 0.48514995, 0.491020888, 0.496933013, 0.502886474, 0.50888133, 0.514917672, 0.520995617,
    0.527115166, 0.533276439, 0.539479494, 0.545724511, 0.55201143, 0.55834043, 0.564711511, 0.571124852,
    0.577580452, 0.584078431, 0.590618849, 0.597201824, 0.603827357, 0.610495567, 0.617206573, 0.623960435,
    0.630757153, 0.637596905, 0.644479692, 0.651405632, 0.658374846, 0.665387332, 0.672443151, 0.679542482,
    0.686685324, 0.693871796, 0.701101899, 0.708375812, 0.715693533, 0.723055124, 0.730460763, 0.73791045,
    0.745404243, 0.752942204, 0.760524511, 0.768151164, 0.775822222, 0.783537805, 0.791297972, 0.799102724,
    0.806952298, 0.814846575, 0.822785735, 0.830769897, 0.838799, 0.846873224, 0.854992628, 0.863157213,
    0.871367097, 0.8796224, 0.887923121, 0.896269381, 0.904661179, 0.913098633, 0.921581864, 0.930110872,
    0.938685715, 0.947306514, 0.955973327, 0.964686275, 0.973445296, 0.982250571, 0.991102099, 1.0,
];

/// Compute WCAG 2.1 relative luminance for an sRGB color in `[0.0, 1.0]`.
#[inline]
pub fn relative_luminance(c: Color) -> f32 {
    0.2126 * SRGB_LINEAR_LUT[c.r() as usize]
        + 0.7152 * SRGB_LINEAR_LUT[c.g() as usize]
        + 0.0722 * SRGB_LINEAR_LUT[c.b() as usize]
}

/// Alpha-composite `fg` over opaque `bg` to obtain the effective rendered foreground color.
#[inline]
pub fn composite_over(fg: Color, bg: Color) -> Color {
    let a = fg.a() as u32;
    if a == 255 {
        return Color::rgb(fg.r(), fg.g(), fg.b());
    }
    if a == 0 {
        return Color::rgb(bg.r(), bg.g(), bg.b());
    }
    let inv = 255 - a;
    let r = div_255_round(fg.r() as u32 * a + bg.r() as u32 * inv) as u8;
    let g = div_255_round(fg.g() as u32 * a + bg.g() as u32 * inv) as u8;
    let b = div_255_round(fg.b() as u32 * a + bg.b() as u32 * inv) as u8;
    Color::rgb(r, g, b)
}

/// Compute WCAG 2.1 contrast ratio in `[1.0, 21.0]` between foreground and background.
pub fn wcag_contrast_ratio(fg: Color, bg: Color) -> f32 {
    let eff_fg = composite_over(fg, bg);
    let l1 = relative_luminance(eff_fg);
    let l2 = relative_luminance(bg);
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    (hi + 0.05) / (lo + 0.05)
}

fn slide_bg_samples(bg: Option<Background>, theme_bg: Color) -> (Color, Option<Color>) {
    match bg {
        Some(Background::Solid(c)) => (c, None),
        Some(Background::Gradient(c1, c2)) => (c1, Some(c2)),
        None => (theme_bg, None),
    }
}

fn worst_contrast_against_slide(fg: Color, elem_bg: Option<Color>, slide_bg: (Color, Option<Color>)) -> f32 {
    let eval = |base_bg: Color| -> f32 {
        let effective_bg = match elem_bg {
            Some(eb) => composite_over(eb, base_bg),
            None => base_bg,
        };
        wcag_contrast_ratio(fg, effective_bg)
    };
    let c1 = eval(slide_bg.0);
    if let Some(b2) = slide_bg.1 {
        c1.min(eval(b2))
    } else {
        c1
    }
}

fn is_placeholder_sentinel(text: &str) -> bool {
    let clean = text.trim();
    clean.is_empty()
        || clean.eq_ignore_ascii_case("click to add title")
        || clean.eq_ignore_ascii_case("click to add subtitle")
        || clean.eq_ignore_ascii_case("click to add text")
        || clean.eq_ignore_ascii_case("[placeholder]")
}

fn textbox_is_placeholder(tb: &crate::elements::TextBox) -> bool {
    // Fast path: check total trimmed length without allocating a String when clearly non-sentinel.
    let mut non_ws_bytes = 0usize;
    for p in &tb.paragraphs {
        for r in &p.runs {
            let t = r.text.trim();
            non_ws_bytes += t.len();
            if non_ws_bytes > 24 {
                return false;
            }
        }
    }
    if non_ws_bytes == 0 {
        return true;
    }
    let text = tb.plain_text();
    is_placeholder_sentinel(&text)
}

/// Lint a presentation deck for layout overflow, WCAG contrast, empty placeholders, and missing images.
pub fn review_deck(deck: &Deck) -> ReviewReport {
    let mut issues = Vec::new();
    let slide_w = deck.width();
    let slide_h = deck.height();

    if deck.slides.is_empty() {
        issues.push(ReviewIssue {
            severity: IssueSeverity::Warning,
            kind: ReviewIssueKind::EmptyDeck,
            slide_index: 0,
            element_index: None,
            message: String::from("Deck has no slides"),
            contrast_ratio: None,
        });
    }

    for (slide_idx, slide) in deck.slides.iter().enumerate() {
        if slide.elements.is_empty() && slide.title.trim().is_empty() && slide.layout != SlideLayout::Blank {
            issues.push(ReviewIssue {
                severity: IssueSeverity::Warning,
                kind: ReviewIssueKind::EmptyPlaceholder,
                slide_index: slide_idx,
                element_index: None,
                message: String::from("Slide has no title or elements"),
                contrast_ratio: None,
            });
        }

        let slide_bg = slide_bg_samples(slide.background_override, deck.theme.palette.background);

        for (elem_idx, elem) in slide.elements.iter().enumerate() {
            let b = elem.bounds();

            // 1. Slide bounds overflow check
            if !b.x.is_finite() || !b.y.is_finite() || !b.w.is_finite() || !b.h.is_finite()
                || b.w <= 0.0
                || b.h <= 0.0
            {
                issues.push(ReviewIssue {
                    severity: IssueSeverity::Error,
                    kind: ReviewIssueKind::BoundsOverflow,
                    slide_index: slide_idx,
                    element_index: Some(elem_idx),
                    message: format!("Element {} has invalid/non-positive dimensions ({:.1}x{:.1})", elem_idx, b.w, b.h),
                    contrast_ratio: None,
                });
            } else if b.x < -0.5 || b.y < -0.5 || b.right() > slide_w + 0.5 || b.bottom() > slide_h + 0.5 {
                issues.push(ReviewIssue {
                    severity: IssueSeverity::Warning,
                    kind: ReviewIssueKind::BoundsOverflow,
                    slide_index: slide_idx,
                    element_index: Some(elem_idx),
                    message: format!(
                        "Element {} overflows slide canvas ({:.0},{:.0}..{:.0},{:.0} vs {:.0}x{:.0})",
                        elem_idx, b.x, b.y, b.right(), b.bottom(), slide_w, slide_h
                    ),
                    contrast_ratio: None,
                });
            }

            // 2. Element-specific checks
            match elem {
                SlideElement::TextBox(tb) => {
                    if textbox_is_placeholder(tb) {
                        issues.push(ReviewIssue {
                            severity: IssueSeverity::Warning,
                            kind: ReviewIssueKind::EmptyPlaceholder,
                            slide_index: slide_idx,
                            element_index: Some(elem_idx),
                            message: format!("TextBox {} is empty or unedited placeholder", elem_idx),
                            contrast_ratio: None,
                        });
                    } else {
                        let mut worst_cr: Option<(f32, f32)> = None;
                        for p in &tb.paragraphs {
                            for r in &p.runs {
                                if r.text.trim().is_empty() {
                                    continue;
                                }
                                let fg = r.color.unwrap_or(deck.theme.palette.foreground);
                                let cr = worst_contrast_against_slide(fg, tb.background, slide_bg);
                                let min_req = if r.font_size >= 24.0 || (r.bold && r.font_size >= 18.66) {
                                    3.0
                                } else {
                                    4.5
                                };
                                if cr < min_req {
                                    if worst_cr.map_or(true, |(prev, _)| cr < prev) {
                                        worst_cr = Some((cr, min_req));
                                    }
                                }
                            }
                        }
                        if let Some((cr, req)) = worst_cr {
                            issues.push(ReviewIssue {
                                severity: IssueSeverity::Warning,
                                kind: ReviewIssueKind::LowContrast,
                                slide_index: slide_idx,
                                element_index: Some(elem_idx),
                                message: format!(
                                    "Low WCAG text contrast {:.2}:1 (minimum {:.1}:1 required)",
                                    cr, req
                                ),
                                contrast_ratio: Some(cr),
                            });
                        }
                    }
                }
                SlideElement::Code(cb) => {
                    if cb.code.trim().is_empty() {
                        issues.push(ReviewIssue {
                            severity: IssueSeverity::Warning,
                            kind: ReviewIssueKind::EmptyPlaceholder,
                            slide_index: slide_idx,
                            element_index: Some(elem_idx),
                            message: format!("CodeBlock {} is empty", elem_idx),
                            contrast_ratio: None,
                        });
                    } else {
                        let cr = wcag_contrast_ratio(cb.text_color, cb.background);
                        let req = if cb.font_size >= 24.0 { 3.0 } else { 4.5 };
                        if cr < req {
                            issues.push(ReviewIssue {
                                severity: IssueSeverity::Warning,
                                kind: ReviewIssueKind::LowContrast,
                                slide_index: slide_idx,
                                element_index: Some(elem_idx),
                                message: format!(
                                    "Low WCAG code contrast {:.2}:1 (minimum {:.1}:1 required)",
                                    cr, req
                                ),
                                contrast_ratio: Some(cr),
                            });
                        }
                    }
                }
                SlideElement::Chart(ch) => {
                    if ch.data.series.iter().all(|sr| sr.values.is_empty()) {
                        issues.push(ReviewIssue {
                            severity: IssueSeverity::Warning,
                            kind: ReviewIssueKind::EmptyPlaceholder,
                            slide_index: slide_idx,
                            element_index: Some(elem_idx),
                            message: format!("Chart {} has no numbers", elem_idx),
                            contrast_ratio: None,
                        });
                    }
                }
                SlideElement::Table(tbl) => {
                    let all_empty = tbl.rows == 0
                        || tbl.cols == 0
                        || tbl.cells.iter().all(|row| row.iter().all(|c| c.text.trim().is_empty()));
                    if all_empty {
                        issues.push(ReviewIssue {
                            severity: IssueSeverity::Warning,
                            kind: ReviewIssueKind::EmptyPlaceholder,
                            slide_index: slide_idx,
                            element_index: Some(elem_idx),
                            message: format!("Table {} has no content", elem_idx),
                            contrast_ratio: None,
                        });
                    } else {
                        let mut worst_cr: Option<f32> = None;
                        for (r_idx, row) in tbl.cells.iter().enumerate() {
                            for cell in row {
                                if cell.text.trim().is_empty() {
                                    continue;
                                }
                                let is_hdr = r_idx == 0 && tbl.has_header_row;
                                let fg = cell.text_color.unwrap_or(if is_hdr {
                                    Color::WHITE
                                } else {
                                    deck.theme.palette.foreground
                                });
                                let cell_bg = cell.background_color.or(if is_hdr {
                                    tbl.header_background
                                } else {
                                    None
                                });
                                let cr = worst_contrast_against_slide(fg, cell_bg, slide_bg);
                                if cr < 4.5 && worst_cr.map_or(true, |p| cr < p) {
                                    worst_cr = Some(cr);
                                }
                            }
                        }
                        if let Some(cr) = worst_cr {
                            issues.push(ReviewIssue {
                                severity: IssueSeverity::Warning,
                                kind: ReviewIssueKind::LowContrast,
                                slide_index: slide_idx,
                                element_index: Some(elem_idx),
                                message: format!("Low WCAG table cell contrast {:.2}:1 (minimum 4.5:1)", cr),
                                contrast_ratio: Some(cr),
                            });
                        }
                    }
                }
                SlideElement::Image(img) => {
                    let valid_decoded = match &img.decoded {
                        Some(d) => d.width > 0 && d.height > 0 && d.pixels.len() >= d.width * d.height,
                        None => {
                            !img.data.is_empty()
                                && sex_image::decode(&img.data, &sex_image::Limits::PHOTO).is_ok()
                        }
                    };
                    if !valid_decoded {
                        issues.push(ReviewIssue {
                            severity: IssueSeverity::Error,
                            kind: ReviewIssueKind::MissingImage,
                            slide_index: slide_idx,
                            element_index: Some(elem_idx),
                            message: format!("Image {} has missing or undecodable image data", elem_idx),
                            contrast_ratio: None,
                        });
                    }
                }
                SlideElement::Shape(_) => {}
            }
        }
    }

    let mut error_count = 0usize;
    let mut warning_count = 0usize;
    let mut info_count = 0usize;
    for issue in &issues {
        match issue.severity {
            IssueSeverity::Error => error_count += 1,
            IssueSeverity::Warning => warning_count += 1,
            IssueSeverity::Info => info_count += 1,
        }
    }

    ReviewReport {
        slide_count: deck.slide_count(),
        error_count,
        warning_count,
        info_count,
        issues,
    }
}

/// Render a compact Deck Review toast banner over the top-right corner of a pixel buffer.
pub fn render_review_toast(report: &ReviewReport, buffer: &mut [u32], width: u32, height: u32) {
    let needed = match (width as usize).checked_mul(height as usize) {
        Some(n) => n,
        None => return,
    };
    if width < 160 || height < 48 || buffer.len() < needed {
        return;
    }
    let mut canvas = match Canvas::new(buffer, width, height) {
        Some(c) => c,
        None => return,
    };

    let banner_w = (width as f32 * 0.72).clamp(140.0, width as f32 - 20.0);
    let banner_h = 34.0;
    let bx = (width as f32 - banner_w - 10.0).max(10.0);
    let by = 10.0;
    let rect = Rect::new(bx, by, banner_w, banner_h);

    let (bg, border) = if report.has_errors() {
        (Color::rgba(0x7F, 0x1D, 0x1D, 240), Color::rgb(0xEF, 0x44, 0x44))
    } else if report.warning_count > 0 {
        (Color::rgba(0x78, 0x35, 0x0F, 240), Color::rgb(0xF5, 0x9E, 0x0B))
    } else {
        (Color::rgba(0x06, 0x4E, 0x3B, 240), Color::rgb(0x10, 0xB9, 0x81))
    };

    canvas.fill_round_rect(rect, 6.0, bg);
    canvas.stroke_round_rect(rect, 6.0, 1.5, border);

    if let Some(font) = sex_font::resolve_font(false, Weight::Regular, false) {
        let msg = report.summary_line();
        let clipped: String = msg.chars().take(((banner_w - 20.0) / 6.5).max(16.0) as usize).collect();
        draw_text_run(
            &font,
            &clipped,
            12.0,
            bx + 10.0,
            by + 21.0,
            Color::WHITE,
            true,
            false,
            canvas.pixels_mut(),
            width,
            height,
        );
    }
}

pub(crate) fn write_escaped_json_str(s: &str, out: &mut String) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b >= 0x20 && b != b'"' && b != b'\\' {
            i += 1;
            continue;
        }
        if start < i {
            out.push_str(&s[start..i]);
        }
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            c => {
                let _ = core::fmt::write(out, format_args!("\\u{:04x}", c as u32));
            }
        }
        i += 1;
        start = i;
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
    out.push('"');
}
