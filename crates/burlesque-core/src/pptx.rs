// SPDX-License-Identifier: GPL-3.0-only
//! OOXML `.pptx` presentation importer and generator.
//!
//! Provides memory-bounded, panic-free parsing of OOXML `.pptx` presentations:
//! - [Content_Types].xml and presentation relationships
//! - Slide size <p:sldSz> and aspect ratio
//! - Palette color extraction from ppt/theme/theme1.xml
//! - Slide shapes <p:sp>, text hierarchy, bullets, typography <a:rPr>
//! - Vector shapes <a:prstGeom> (rect, roundRect, ellipse, line, arrow)
//! - Tables <p:graphicFrame> / <a:tbl>
//! - Embedded media pictures <p:pic> via slide rels
//! - Speaker notes <p:notes> from ppt/notesSlides/notesSlideN.xml
//! - Slide transitions <p:transition> (dissolve, push, wipe, zoom, fade)
//!
//! Also provides `export_pptx(&Deck) -> Result<Vec<u8>>` to serialize multi-slide
//! presentations with themes, transitions, shapes, tables, and speaker notes.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use sex_canvas::{Color, Rect};
use crate::deck::{AspectRatio, Deck, Slide};
use crate::elements::{
    FitMode, ImageElement, Paragraph, Shape, ShapeKind, SlideElement, StrokeStyle, TableCell,
    TableElement, TextAlign, TextBox, TextRun, Transition,
};
use crate::layout::SlideLayout;
use crate::xml_utils::XmlNode;
use crate::{Error, Result};

/// Maximum allowed uncompressed size per archive member (32 MiB).
pub const MAX_ARCHIVE_MEMBER_BYTES: usize = 32 * 1024 * 1024;
/// Maximum cumulative extracted bytes per archive import (128 MiB).
pub const MAX_ARCHIVE_TOTAL_BYTES: usize = 128 * 1024 * 1024;
/// Maximum number of archive entries allowed to prevent zip DOS.
pub const MAX_ARCHIVE_ENTRIES: usize = 2048;
/// Maximum number of slides parsed per deck.
pub const MAX_SLIDES: usize = 500;

struct BoundedSink<'a> {
    out: &'a mut Vec<u8>,
    member_limit: usize,
    total_extracted: &'a mut usize,
    total_limit: usize,
}

impl<'a> sex_archive::Sink for BoundedSink<'a> {
    fn write_all(&mut self, data: &[u8]) -> core::result::Result<(), sex_archive::IoError> {
        let new_member = self.out.len().saturating_add(data.len());
        if new_member > self.member_limit {
            return Err(sex_archive::IoError("archive member exceeds 32 MiB limit"));
        }
        let new_total = (*self.total_extracted).saturating_add(data.len());
        if new_total > self.total_limit {
            return Err(sex_archive::IoError("total archive extracted bytes exceed 128 MiB limit"));
        }
        *self.total_extracted = new_total;
        self.out.extend_from_slice(data);
        Ok(())
    }
}

/// Extract entry bytes from a zip archive by path (normalizing separators) with defensive size bounds.
pub fn extract_archive_file(
    archive: &sex_archive::Archive<&[u8]>,
    target_path: &str,
    total_extracted: &mut usize,
) -> Option<Vec<u8>> {
    let clean = target_path.replace('\\', "/");
    let trimmed = clean.trim_start_matches('/');

    let extract_idx = |idx: usize, total: &mut usize| -> Option<Vec<u8>> {
        let entry = archive.entries().get(idx)?;
        if entry.size_known && entry.size > MAX_ARCHIVE_MEMBER_BYTES as u64 {
            return None;
        }
        let mut out = Vec::new();
        let mut sink = BoundedSink {
            out: &mut out,
            member_limit: MAX_ARCHIVE_MEMBER_BYTES,
            total_extracted: total,
            total_limit: MAX_ARCHIVE_TOTAL_BYTES,
        };
        if archive.extract(idx, &mut sink, &mut sex_archive::no_progress).is_ok() {
            Some(out)
        } else {
            None
        }
    };

    if let Some(idx) = archive.find(trimmed) {
        if let Some(data) = extract_idx(idx, total_extracted) {
            return Some(data);
        }
    }
    // Case-insensitive fallback
    for (i, entry) in archive.entries().iter().enumerate() {
        if entry.path.eq_ignore_ascii_case(trimmed) {
            if let Some(data) = extract_idx(i, total_extracted) {
                return Some(data);
            }
        }
    }
    None
}

/// Parse a hex color string like "FF0077" into Color safely without char-boundary slice panics.
pub fn parse_hex_color(hex: &str) -> Option<Color> {
    let clean = hex.trim_start_matches('#');
    let b = clean.as_bytes();
    if b.len() == 6 && b.iter().all(|c| c.is_ascii_hexdigit()) {
        let r = u8::from_str_radix(core::str::from_utf8(&b[0..2]).ok()?, 16).ok()?;
        let g = u8::from_str_radix(core::str::from_utf8(&b[2..4]).ok()?, 16).ok()?;
        let b_val = u8::from_str_radix(core::str::from_utf8(&b[4..6]).ok()?, 16).ok()?;
        Some(Color::rgb(r, g, b_val))
    } else if b.len() == 8 && b.iter().all(|c| c.is_ascii_hexdigit()) {
        let a = u8::from_str_radix(core::str::from_utf8(&b[0..2]).ok()?, 16).ok()?;
        let r = u8::from_str_radix(core::str::from_utf8(&b[2..4]).ok()?, 16).ok()?;
        let g = u8::from_str_radix(core::str::from_utf8(&b[4..6]).ok()?, 16).ok()?;
        let b_val = u8::from_str_radix(core::str::from_utf8(&b[6..8]).ok()?, 16).ok()?;
        Some(Color::rgba(r, g, b_val, a))
    } else {
        None
    }
}

/// Convert EMU coordinates to deck logical points with overflow and NaN checks.
/// Deck pixels per typographic point: the slide is emu_h / 12700 points tall.
fn px_per_pt(emu_h: f32, deck_h: f32) -> f32 {
    if emu_h.is_finite() && emu_h > 0.0 && deck_h.is_finite() && deck_h > 0.0 { deck_h / (emu_h / 12_700.0) } else { deck_h / 540.0 }
}

fn emu_to_pixels(emu: f32, emu_total: f32, logical_total: f32) -> f32 {
    if !emu.is_finite() {
        return 0.0;
    }
    let res = if emu_total.is_finite() && emu_total > 0.0 && logical_total.is_finite() && logical_total > 0.0 {
        (emu / emu_total) * logical_total
    } else {
        emu / 9525.0
    };
    if res.is_finite() {
        res.clamp(-100_000.0, 100_000.0)
    } else {
        0.0
    }
}

/// Import PPTX presentation from raw container bytes.
pub fn import_pptx(bytes: &[u8]) -> Result<Deck> {
    let archive = sex_archive::Archive::open(bytes).map_err(|_| Error::InvalidFormat)?;
    if archive.entries().len() > MAX_ARCHIVE_ENTRIES {
        return Err(Error::MalformedDocument);
    }
    let mut total_extracted = 0usize;

    // 1. Read ppt/presentation.xml
    let pres_bytes = extract_archive_file(&archive, "ppt/presentation.xml", &mut total_extracted)
        .ok_or(Error::MalformedDocument)?;
    let pres_str = core::str::from_utf8(&pres_bytes).map_err(|_| Error::MalformedDocument)?;
    let pres_xml = XmlNode::parse(pres_str).map_err(|_| Error::MalformedDocument)?;

    // Parse slide size <p:sldSz cx="..." cy="..."/>
    let (slide_emu_w, slide_emu_h) = if let Some(sld_sz) = pres_xml.child("sldSz") {
        let cx = sld_sz.attr("cx").and_then(|v| v.parse::<f32>().ok()).unwrap_or(12192000.0);
        let cy = sld_sz.attr("cy").and_then(|v| v.parse::<f32>().ok()).unwrap_or(6858000.0);
        (cx, cy)
    } else {
        (12192000.0, 6858000.0) // 16:9 standard
    };

    let ratio = if slide_emu_h > 0.0 { slide_emu_w / slide_emu_h } else { 16.0 / 9.0 };
    let aspect_ratio = if (ratio - 16.0 / 9.0).abs() < 0.08 {
        AspectRatio::Ratio16x9
    } else if (ratio - 16.0 / 10.0).abs() < 0.08 {
        AspectRatio::Ratio16x10
    } else if (ratio - 4.0 / 3.0).abs() < 0.08 {
        AspectRatio::Ratio4x3
    } else {
        AspectRatio::Custom {
            width: 1920.0,
            height: (1920.0 / ratio).max(400.0),
        }
    };

    let mut deck = Deck::new(aspect_ratio);
    deck.slide_emu = Some((slide_emu_w as u64, slide_emu_h as u64));

    // Parse theme colors if present: ppt/theme/theme1.xml
    if let Some(theme_bytes) = extract_archive_file(&archive, "ppt/theme/theme1.xml", &mut total_extracted) {
        if let Ok(theme_str) = core::str::from_utf8(&theme_bytes) {
            if let Ok(theme_xml) = XmlNode::parse(theme_str) {
                let mut schemes = Vec::new();
                theme_xml.find_all("clrScheme", &mut schemes);
                if let Some(scheme) = schemes.first() {
                    let parse_node_clr = |node_name: &str| -> Option<Color> {
                        let node = scheme.child(node_name)?;
                        if let Some(srgb) = node.child("srgbClr") {
                            if let Some(val) = srgb.attr("val") {
                                return parse_hex_color(val);
                            }
                        }
                        None
                    };
                    if let Some(c) = parse_node_clr("dk1") {
                        deck.theme.palette.foreground = c;
                    }
                    if let Some(c) = parse_node_clr("lt1") {
                        deck.theme.palette.background = c;
                    }
                    if let Some(c) = parse_node_clr("accent1") {
                        deck.theme.palette.primary_accent = c;
                    }
                    if let Some(c) = parse_node_clr("accent2") {
                        deck.theme.palette.secondary_accent = c;
                    }
                }
            }
        }
    }

    // 2. Read presentation relationships to map rId -> slide path
    let mut slide_rels = Vec::new();
    if let Some(rels_bytes) = extract_archive_file(&archive, "ppt/_rels/presentation.xml.rels", &mut total_extracted) {
        if let Ok(rels_str) = core::str::from_utf8(&rels_bytes) {
            if let Ok(rels_xml) = XmlNode::parse(rels_str) {
                for rel in rels_xml.children_named("Relationship") {
                    let id = rel.attr("Id").unwrap_or("");
                    let target = rel.attr("Target").unwrap_or("");
                    let rel_type = rel.attr("Type").unwrap_or("");
                    // Slides only: slideMaster and slideLayout targets also contain "slide".
                    let is_slide = if rel_type.is_empty() { target.contains("slides/slide") } else { rel_type.ends_with("/slide") };
                    if is_slide {
                        let full_target = if target.starts_with('/') {
                            String::from(target.trim_start_matches('/'))
                        } else if target.starts_with("ppt/") {
                            String::from(target)
                        } else {
                            format!("ppt/{}", target.trim_start_matches('/'))
                        };
                        slide_rels.push((String::from(id), full_target));
                    }
                }
            }
        }
    }

    // Determine slide order from <p:sldIdLst>
    let mut ordered_slide_paths = Vec::new();
    if let Some(sld_id_lst) = pres_xml.child("sldIdLst") {
        for sld_id in sld_id_lst.children_named("sldId") {
            // r:id, not id: attr("id") would answer the numeric slide id first.
            if let Some(rid) = sld_id.attributes.iter().find(|(k, _)| k == "r:id" || (k.ends_with(":id") && k.len() > 3)).map(|(_, v)| v.as_str()) {
                if let Some((_, target)) = slide_rels.iter().find(|(id, _)| id == rid) {
                    ordered_slide_paths.push(target.clone());
                }
            }
        }
    }

    if ordered_slide_paths.is_empty() {
        for (_, target) in &slide_rels {
            ordered_slide_paths.push(target.clone());
        }
        if ordered_slide_paths.is_empty() {
            for entry in archive.entries() {
                if entry.path.starts_with("ppt/slides/slide") && entry.path.ends_with(".xml") {
                    ordered_slide_paths.push(entry.path.clone());
                }
            }
            ordered_slide_paths.sort();
        }
    }

    ordered_slide_paths.truncate(MAX_SLIDES);

    // 3. Parse each slide
    for (slide_idx, slide_path) in ordered_slide_paths.iter().enumerate() {
        let Some(slide_data) = extract_archive_file(&archive, slide_path, &mut total_extracted) else {
            continue;
        };
        let Ok(slide_xml_str) = core::str::from_utf8(&slide_data) else {
            continue;
        };
        let Ok(slide_xml) = XmlNode::parse(slide_xml_str) else {
            continue;
        };

        let mut slide = Slide::new((slide_idx + 1) as u64, SlideLayout::Blank);

        // Slide rels for images and notes
        let slide_rels_path = {
            let mut parts: Vec<&str> = slide_path.split('/').collect();
            if let Some(file) = parts.pop() {
                parts.push("_rels");
                let rels_name = format!("{}.rels", file);
                parts.push(&rels_name);
                parts.join("/")
            } else {
                String::new()
            }
        };

        let mut img_rels = Vec::new();
        let mut chart_rels: Vec<(String, String)> = Vec::new();
        let mut notes_slide_path = None;
        let mut layout_path = None;
        if let Some(slide_rels_data) = extract_archive_file(&archive, &slide_rels_path, &mut total_extracted) {
            if let Ok(slide_rels_str) = core::str::from_utf8(&slide_rels_data) {
                if let Ok(slide_rels_xml) = XmlNode::parse(slide_rels_str) {
                    for rel in slide_rels_xml.children_named("Relationship") {
                        let id = rel.attr("Id").unwrap_or("");
                        let target = rel.attr("Target").unwrap_or("");
                        let rel_type = rel.attr("Type").unwrap_or("");
                        if rel_type.ends_with("/chart") {
                            chart_rels.push((String::from(id), resolve_relative_path(slide_path, target)));
                        } else if rel_type.ends_with("/image") || target.contains("media/") {
                            let clean_target = resolve_relative_path(slide_path, target);
                            img_rels.push((String::from(id), clean_target));
                        } else if rel_type.ends_with("/notesSlide") || target.contains("notesSlide") {
                            notes_slide_path = Some(resolve_relative_path(slide_path, target));
                        } else if rel_type.ends_with("/slideLayout") {
                            layout_path = Some(resolve_relative_path(slide_path, target));
                        }
                    }
                }
            }
        }

        // Speaker notes
        if let Some(notes_path) = notes_slide_path {
            if let Some(notes_data) = extract_archive_file(&archive, &notes_path, &mut total_extracted) {
                if let Ok(notes_str) = core::str::from_utf8(&notes_data) {
                    if let Ok(notes_xml) = XmlNode::parse(notes_str) {
                        let mut notes_text = String::new();
                        let mut paragraphs = Vec::new();
                        notes_xml.find_all("p", &mut paragraphs);
                        for p in paragraphs {
                            let mut text_nodes = Vec::new();
                            p.find_all("t", &mut text_nodes);
                            let mut p_text = String::new();
                            for t in text_nodes {
                                p_text.push_str(&t.text);
                            }
                            let trimmed = p_text.trim();
                            if !trimmed.is_empty() && trimmed != "<#>" {
                                if !notes_text.is_empty() {
                                    notes_text.push('\n');
                                }
                                notes_text.push_str(trimmed);
                            }
                        }
                        slide.set_speaker_notes(notes_text);
                    }
                }
            }
        }

        // Parse slide transition <p:transition>
        let mut trans_nodes = Vec::new();
        slide_xml.find_all("transition", &mut trans_nodes);
        if let Some(trans) = trans_nodes.first() {
            if trans.child("dissolve").is_some() {
                slide.transition = Transition::Dissolve;
            } else if let Some(push) = trans.child("push") {
                if push.attr("dir") == Some("r") {
                    slide.transition = Transition::PushRight;
                } else {
                    slide.transition = Transition::PushLeft;
                }
            } else if trans.child("wipe").is_some() {
                slide.transition = Transition::WipeRight;
            } else if trans.child("zoom").is_some() {
                slide.transition = Transition::ZoomIn;
            } else if trans.child("fade").is_some() {
                slide.transition = Transition::Fade;
            }
        }

        // Parse shapes and text boxes <p:sp>
        let mut shape_nodes = Vec::new();
        slide_xml.find_all("sp", &mut shape_nodes);
        // Connectors (lines and arrows between shapes) are shapes too.
        slide_xml.find_all("cxnSp", &mut shape_nodes);
        // Placeholders with no position of their own take it from the layout, then the master.
        let inherited = layout_path.as_deref().map(|l| placeholder_frames(&archive, l, &mut total_extracted)).unwrap_or_default();
        for sp in shape_nodes {
            let frame = placeholder_key(sp).and_then(|k| inherited.iter().find(|(_, i, _)| k.1.is_some() && *i == k.1).or_else(|| inherited.iter().find(|(t, _, _)| same_ph_type(t, &k.0))).map(|f| f.2));
            let accents = (deck.theme.palette.primary_accent, deck.theme.palette.secondary_accent);
            parse_pptx_shape(sp, frame, accents, slide_emu_w, slide_emu_h, deck.width(), deck.height(), &mut slide);
        }

        // Parse tables <p:graphicFrame> / <a:tbl>
        let mut gf_nodes = Vec::new();
        slide_xml.find_all("graphicFrame", &mut gf_nodes);
        for gf in gf_nodes {
            if let Some(chart) = parse_pptx_chart(gf, &chart_rels, &archive, &mut total_extracted, slide_emu_w, slide_emu_h, deck.width(), deck.height()) {
                slide.add_element(SlideElement::Chart(chart));
                continue;
            }
            parse_pptx_graphic_frame(gf, slide_emu_w, slide_emu_h, deck.width(), deck.height(), &mut slide);
        }

        // Parse pictures <p:pic>
        let mut pic_nodes = Vec::new();
        slide_xml.find_all("pic", &mut pic_nodes);
        for pic in pic_nodes {
            parse_pptx_picture(
                pic,
                &img_rels,
                &archive,
                &mut total_extracted,
                slide_emu_w,
                slide_emu_h,
                deck.width(),
                deck.height(),
                &mut slide,
            );
        }

        deck.slides.push(slide);
    }

    if deck.slides.is_empty() {
        deck.add_slide(SlideLayout::TitleSlide);
    }

    Ok(deck)
}

fn resolve_relative_path(base_file: &str, relative: &str) -> String {
    let mut parts: Vec<&str> = base_file.split('/').collect();
    parts.pop(); // remove filename
    for seg in relative.split('/') {
        if seg == "." {
            continue;
        } else if seg == ".." {
            parts.pop();
        } else {
            parts.push(seg);
        }
    }
    parts.join("/")
}

/// A placeholder's type (default "body"... "obj" when absent) and idx, if `sp` is one.
fn placeholder_key(sp: &XmlNode) -> Option<(String, Option<String>)> {
    let ph = sp.child("nvSpPr")?.child("nvPr")?.child("ph")?;
    Some((String::from(ph.attr("type").unwrap_or("body")), ph.attr("idx").map(String::from)))
}

fn same_ph_type(a: &str, b: &str) -> bool {
    fn norm(t: &str) -> &str { match t { "ctrTitle" => "title", "subTitle" | "obj" => "body", o => o } }
    norm(a) == norm(b)
}

fn xfrm_emu(sp: &XmlNode) -> Option<[f32; 4]> {
    let xfrm = sp.child("spPr")?.child("xfrm")?;
    let g = |tag: &str, a: &str| xfrm.child(tag).and_then(|o| o.attr(a)).and_then(|v| v.parse::<f32>().ok());
    Some([g("off", "x")?, g("off", "y")?, g("ext", "cx")?, g("ext", "cy")?])
}

/// Placeholder frames (type, idx, EMU rect) of a slide layout, with the master's for
/// placeholders the layout leaves unplaced (ECMA-376 19.3.1.36 inheritance).
fn placeholder_frames(archive: &sex_archive::Archive<&[u8]>, layout: &str, total: &mut usize) -> Vec<(String, Option<String>, [f32; 4])> {
    let mut out = Vec::new();
    let mut part = String::from(layout);
    for _ in 0..2 {
        let Some(bytes) = extract_archive_file(archive, &part, total) else { break };
        let Some(xml) = core::str::from_utf8(&bytes).ok().and_then(|x| XmlNode::parse(x).ok()) else { break };
        let mut sps = Vec::new();
        xml.find_all("sp", &mut sps);
        for sp in sps {
            let (Some((t, idx)), Some(r)) = (placeholder_key(sp), xfrm_emu(sp)) else { continue };
            if !out.iter().any(|(ot, oi, _): &(String, Option<String>, [f32; 4])| (idx.is_some() && *oi == idx) || (oi.is_none() && idx.is_none() && *ot == t)) {
                out.push((t, idx, r));
            }
        }
        // On to the master this layout uses.
        let rels = {
            let mut parts: Vec<&str> = part.split('/').collect();
            let file = parts.pop().unwrap_or("");
            format!("{}/_rels/{}.rels", parts.join("/"), file)
        };
        let Some(rb) = extract_archive_file(archive, &rels, total) else { break };
        let Some(rx) = core::str::from_utf8(&rb).ok().and_then(|x| XmlNode::parse(x).ok()) else { break };
        let Some(master) = rx.children_named("Relationship").find(|r| r.attr("Type").is_some_and(|t| t.ends_with("/slideMaster"))).and_then(|r| r.attr("Target")) else { break };
        part = resolve_relative_path(&part, master);
    }
    out
}

fn parse_pptx_shape(
    sp: &XmlNode,
    inherited: Option<[f32; 4]>,
    accents: (Color, Color),
    emu_w: f32,
    emu_h: f32,
    deck_w: f32,
    deck_h: f32,
    slide: &mut Slide,
) {
    // 1. Transform / Bounds
    let mut bounds = Rect::new(0.0, 0.0, 200.0, 100.0);
    if let (None, Some([x, y, cx, cy])) = (xfrm_emu(sp), inherited) {
        bounds = Rect::new(emu_to_pixels(x, emu_w, deck_w), emu_to_pixels(y, emu_h, deck_h), emu_to_pixels(cx, emu_w, deck_w).max(0.0), emu_to_pixels(cy, emu_h, deck_h).max(0.0));
    }
    if let Some(sp_pr) = sp.child("spPr") {
        if let Some(xfrm) = sp_pr.child("xfrm") {
            let x = xfrm
                .child("off")
                .and_then(|o| o.attr("x"))
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0);
            let y = xfrm
                .child("off")
                .and_then(|o| o.attr("y"))
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0);
            let cx = xfrm
                .child("ext")
                .and_then(|e| e.attr("cx"))
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(1000.0);
            let cy = xfrm
                .child("ext")
                .and_then(|e| e.attr("cy"))
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(1000.0);

            let w = emu_to_pixels(cx, emu_w, deck_w).max(0.0);
            let h = emu_to_pixels(cy, emu_h, deck_h).max(0.0);
            bounds = Rect::new(
                emu_to_pixels(x, emu_w, deck_w),
                emu_to_pixels(y, emu_h, deck_h),
                w,
                h,
            );
        }
    }

    let is_title_ph = sp
        .child("nvSpPr")
        .and_then(|n| n.child("nvPr"))
        .and_then(|n| n.child("ph"))
        .map(|ph| {
            let t = ph.attr("type").unwrap_or("title");
            t == "title" || t == "ctrTitle"
        })
        .unwrap_or(false);

    // 2. Shape geometry, fill and stroke
    let mut shape_kind = None;
    let mut fill_color = None;
    let mut stroke = None;

    if let Some(sp_pr) = sp.child("spPr") {
        if let Some(geom) = sp_pr.child("prstGeom") {
            if let Some(prst) = geom.attr("prst") {
                shape_kind = Some(match prst {
                    "roundRect" => ShapeKind::RoundedRect { radius: 16.0 },
                    "ellipse" => ShapeKind::Ellipse,
                    "line" | "straightConnector1" => ShapeKind::Line,
                    "rightArrow" => ShapeKind::Arrow,
                    _ => ShapeKind::Rect,
                });
            }
        }

        // Fill
        if let Some(solid_fill) = sp_pr.child("solidFill") {
            if let Some(srgb) = solid_fill.child("srgbClr") {
                if let Some(val) = srgb.attr("val") {
                    fill_color = parse_hex_color(val);
                }
            }
        }

        // Stroke
        if let Some(ln) = sp_pr.child("ln") {
            let width_emu = ln.attr("w").and_then(|v| v.parse::<f32>().ok()).unwrap_or(12700.0);
            let stroke_w = emu_to_pixels(width_emu, emu_w, deck_w).max(1.0);
            let mut stroke_color = Color::BLACK;
            if let Some(solid_fill) = ln.child("solidFill") {
                if let Some(srgb) = solid_fill.child("srgbClr") {
                    if let Some(val) = srgb.attr("val") {
                        if let Some(c) = parse_hex_color(val) {
                            stroke_color = c;
                        }
                    }
                }
            }
            stroke = Some(StrokeStyle {
                color: stroke_color,
                width: stroke_w,
            });
        }
    }

    // 3. Text Body
    let mut text_box = None;
    if let Some(tx_body) = sp.child("txBody") {
        let mut paragraphs = Vec::new();
        for p in tx_body.children_named("p") {
            let mut paragraph = Paragraph::new();

            // Paragraph properties
            if let Some(p_pr) = p.child("pPr") {
                if let Some(lvl) = p_pr.attr("lvl").and_then(|v| v.parse::<u8>().ok()) {
                    paragraph.bullet_level = lvl.min(8).saturating_add(1);
                }
                if let Some(algn) = p_pr.attr("algn") {
                    paragraph.alignment = match algn {
                        "ctr" => TextAlign::Center,
                        "r" => TextAlign::Right,
                        "just" => TextAlign::Justify,
                        _ => TextAlign::Left,
                    };
                }
            }

            // Runs
            for r in p.children_named("r") {
                let mut run_text = String::new();
                if let Some(t) = r.child("t") {
                    run_text = t.text.clone();
                }

                if !run_text.is_empty() {
                    let mut font_sz = 24.0;
                    let mut bold = false;
                    let mut italic = false;
                    let mut text_color = None;

                    if let Some(r_pr) = r.child("rPr") {
                        if let Some(sz) = r_pr.attr("sz").and_then(|v| v.parse::<f32>().ok()) {
                            let computed = (sz / 100.0) * px_per_pt(emu_h, deck_h);
                            if computed.is_finite() && computed > 0.0 {
                                font_sz = computed.clamp(4.0, 400.0);
                            }
                        }
                        bold = r_pr.attr("b") == Some("1");
                        italic = r_pr.attr("i") == Some("1");
                        if let Some(solid_fill) = r_pr.child("solidFill") {
                            if let Some(srgb) = solid_fill.child("srgbClr") {
                                if let Some(val) = srgb.attr("val") {
                                    text_color = parse_hex_color(val);
                                }
                            }
                        }
                    }

                    let mut run = TextRun::plain(run_text, font_sz);
                    if bold {
                        run = run.bold();
                    }
                    if italic {
                        run = run.italic();
                    }
                    if let Some(c) = text_color {
                        run = run.with_color(c);
                    }
                    paragraph.push_run(run);
                }
            }

            if !paragraph.runs.is_empty() {
                paragraphs.push(paragraph);
            }
        }

        if !paragraphs.is_empty() {
            let mut tb = TextBox::new(bounds);
            tb.paragraphs = paragraphs;
            if slide.title.is_empty() || is_title_ph {
                slide.title = tb.plain_text();
            }
            text_box = Some(tb);
        }
    }

    // A connector is a line even when it names another preset.
    if sp.name == "cxnSp" || sp.name.ends_with(":cxnSp") { shape_kind = Some(ShapeKind::Line); }
    // No fill or line of its own: the theme's, by <p:style> fillRef/lnRef (idx 0 = none).
    if let Some(style) = sp.child("style") {
        let scheme = |r: &XmlNode| -> Option<Color> {
            if let Some(v) = r.child("srgbClr").and_then(|c| c.attr("val")) { return parse_hex_color(v); }
            let sc = r.child("schemeClr")?;
            let base = if sc.attr("val") == Some("accent2") { accents.1 } else { accents.0 };
            // <a:shade val="50000"/>: that much of the colour (named guess: linear, no gamma).
            match sc.child("shade").and_then(|s| s.attr("val")).and_then(|v| v.parse::<f32>().ok()) {
                Some(k) => { let k = (k / 100_000.0).clamp(0.0, 1.0); Some(Color::rgb((base.r() as f32 * k) as u8, (base.g() as f32 * k) as u8, (base.b() as f32 * k) as u8)) }
                None => Some(base),
            }
        };
        let idx = |r: &XmlNode| r.attr("idx").and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
        if fill_color.is_none() && sp.name != "cxnSp" && !sp.name.ends_with(":cxnSp") {
            if let Some(r) = style.child("fillRef").filter(|r| idx(r) > 0) { fill_color = scheme(r); }
        }
        if stroke.is_none() {
            if let Some(r) = style.child("lnRef").filter(|r| idx(r) > 0) {
                // Theme line widths are 9525, 25400, 38100 EMU for idx 1..3 in Office's default theme.
                let w = [9_525.0, 25_400.0, 38_100.0][(idx(r) as usize).clamp(1, 3) - 1];
                stroke = scheme(r).map(|color| StrokeStyle { color, width: emu_to_pixels(w, emu_w, deck_w).max(1.0) });
            }
        }
    }
    if shape_kind == Some(ShapeKind::Line) && stroke.is_none() { stroke = Some(StrokeStyle { color: Color::BLACK, width: 1.0 }); }

    // Add Shape if geometric fill or stroke is specified
    if let Some(kind) = shape_kind {
        if fill_color.is_some() || stroke.is_some() {
            slide.add_element(SlideElement::Shape(Shape {
                kind,
                bounds,
                fill: fill_color,
                stroke,
                magic_key: None,
            }));
        }
    }

    // Add TextBox
    if let Some(tb) = text_box {
        slide.add_element(SlideElement::TextBox(tb));
    }
}

/// The part's relationships file: `a/b/c.xml` -> `a/b/_rels/c.xml.rels`.
fn rels_path(part: &str) -> String {
    match part.rsplit_once('/') {
        Some((dir, file)) => format!("{dir}/_rels/{file}.rels"),
        None => format!("_rels/{part}.rels"),
    }
}

/// The `r:id`s a part's XML refers to.
fn rel_ids(xml: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(i) = rest.find("r:id=\"") {
        rest = &rest[i + 6..];
        if let Some(e) = rest.find('"') {
            out.push(String::from(&rest[..e]));
            rest = &rest[e..];
        }
    }
    out
}

/// A `<p:graphicFrame>` holding a chart: its numbers, and the chart part (and the
/// workbook behind it) kept for a faithful save.
#[allow(clippy::too_many_arguments)]
fn parse_pptx_chart(
    gf: &XmlNode,
    chart_rels: &[(String, String)],
    archive: &sex_archive::Archive<&[u8]>,
    total_extracted: &mut usize,
    emu_w: f32,
    emu_h: f32,
    deck_w: f32,
    deck_h: f32,
) -> Option<crate::chart::ChartElement> {
    let mut charts = Vec::new();
    gf.find_all("chart", &mut charts);
    let id = charts.iter().find_map(|c| c.attr("id"))?;
    let (_, path) = chart_rels.iter().find(|(i, _)| i == id)?;
    let bytes = extract_archive_file(archive, path, total_extracted)?;
    let xml = String::from(core::str::from_utf8(&bytes).ok()?);
    let data = crate::chart::parse_chart_xml(&xml)?;
    let xfrm = gf.child("xfrm");
    let n = |a: Option<&XmlNode>, k: &str, d: f32| a.and_then(|o| o.attr(k)).and_then(|v| v.parse::<f32>().ok()).unwrap_or(d);
    let (off, ext) = (xfrm.and_then(|x| x.child("off")), xfrm.and_then(|x| x.child("ext")));
    let bounds = Rect::new(
        emu_to_pixels(n(off, "x", 0.0), emu_w, deck_w),
        emu_to_pixels(n(off, "y", 0.0), emu_h, deck_h),
        emu_to_pixels(n(ext, "cx", 1000.0), emu_w, deck_w).max(20.0),
        emu_to_pixels(n(ext, "cy", 1000.0), emu_h, deck_h).max(20.0),
    );
    // The workbook behind the chart (externalData), the only part its XML may name.
    let mut workbook = None;
    let mut keep = true;
    let ids = rel_ids(&xml);
    if !ids.is_empty() {
        let rels = extract_archive_file(archive, &rels_path(path), total_extracted).and_then(|b| String::from_utf8(b).ok());
        let rels = rels.as_deref().and_then(|r| XmlNode::parse(r).ok());
        let external = XmlNode::parse(&xml).ok().and_then(|root| {
            let mut e = Vec::new();
            root.find_all("externalData", &mut e);
            e.first().and_then(|n| n.attr("id")).map(String::from)
        });
        for rid in &ids {
            let target = rels.as_ref().and_then(|r| r.children_named("Relationship").find(|x| x.attr("Id") == Some(rid.as_str())).map(|x| (String::from(x.attr("Type").unwrap_or("")), String::from(x.attr("Target").unwrap_or("")))));
            match target {
                Some((ty, t)) if Some(rid) == external.as_ref() && ty.ends_with("/package") => {
                    workbook = extract_archive_file(archive, &resolve_relative_path(path, &t), total_extracted);
                    keep &= workbook.is_some();
                }
                _ => keep = false,
            }
        }
    }
    let source = keep.then(|| crate::chart::ChartSource { xml, workbook, data: data.clone() });
    Some(crate::chart::ChartElement { bounds, data, magic_key: None, source })
}

fn parse_pptx_graphic_frame(
    gf: &XmlNode,
    emu_w: f32,
    emu_h: f32,
    deck_w: f32,
    deck_h: f32,
    slide: &mut Slide,
) {
    let mut bounds = Rect::new(100.0, 100.0, 600.0, 300.0);
    if let Some(xfrm) = gf.child("xfrm") {
        let x = xfrm.child("off").and_then(|o| o.attr("x")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        let y = xfrm.child("off").and_then(|o| o.attr("y")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
        let cx = xfrm.child("ext").and_then(|e| e.attr("cx")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(1000.0);
        let cy = xfrm.child("ext").and_then(|e| e.attr("cy")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(1000.0);
        bounds = Rect::new(
            emu_to_pixels(x, emu_w, deck_w),
            emu_to_pixels(y, emu_h, deck_h),
            emu_to_pixels(cx, emu_w, deck_w).max(20.0),
            emu_to_pixels(cy, emu_h, deck_h).max(20.0),
        );
    }

    let mut tbl_nodes = Vec::new();
    gf.find_all("tbl", &mut tbl_nodes);
    let Some(tbl) = tbl_nodes.first() else {
        return;
    };

    let mut tr_nodes = Vec::new();
    tbl.find_all("tr", &mut tr_nodes);
    if tr_nodes.is_empty() {
        return;
    }

    let rows_count = tr_nodes.len().min(50);
    let cols_count = tr_nodes[0].children_named("tc").count().min(50).max(1);

    let mut table = TableElement::new(bounds, rows_count, cols_count);

    for (r, tr) in tr_nodes.iter().enumerate().take(rows_count) {
        let mut tc_nodes = Vec::new();
        tr.find_all("tc", &mut tc_nodes);
        for (c, tc) in tc_nodes.iter().enumerate().take(cols_count) {
            let mut text_nodes = Vec::new();
            tc.find_all("t", &mut text_nodes);
            let mut cell_text = String::new();
            for t in text_nodes {
                cell_text.push_str(&t.text);
            }
            let is_header = r == 0;
            let mut cell = TableCell::new(cell_text.trim());
            cell.bold = is_header;
            table.set_cell(r, c, cell);
        }
    }

    slide.add_element(SlideElement::Table(table));
}

fn parse_pptx_picture(
    pic: &XmlNode,
    img_rels: &[(String, String)],
    archive: &sex_archive::Archive<&[u8]>,
    total_extracted: &mut usize,
    emu_w: f32,
    emu_h: f32,
    deck_w: f32,
    deck_h: f32,
    slide: &mut Slide,
) {
    let mut bounds = Rect::new(0.0, 0.0, 300.0, 200.0);
    if let Some(sp_pr) = pic.child("spPr") {
        if let Some(xfrm) = sp_pr.child("xfrm") {
            let x = xfrm.child("off").and_then(|o| o.attr("x")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
            let y = xfrm.child("off").and_then(|o| o.attr("y")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
            let cx = xfrm.child("ext").and_then(|e| e.attr("cx")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(1000.0);
            let cy = xfrm.child("ext").and_then(|e| e.attr("cy")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(1000.0);
            let w = emu_to_pixels(cx, emu_w, deck_w).max(0.0);
            let h = emu_to_pixels(cy, emu_h, deck_h).max(0.0);
            bounds = Rect::new(
                emu_to_pixels(x, emu_w, deck_w),
                emu_to_pixels(y, emu_h, deck_h),
                w,
                h,
            );
        }
    }

    let mut img_data = None;
    if let Some(blip_fill) = pic.child("blipFill") {
        if let Some(blip) = blip_fill.child("blip") {
            if let Some(embed_id) = blip.attr("embed") {
                if let Some((_, img_path)) = img_rels.iter().find(|(id, _)| id == embed_id) {
                    if let Some(bytes) = extract_archive_file(archive, img_path, total_extracted) {
                        img_data = Some(bytes);
                    }
                }
            }
        }
    }

    if let Some(data) = img_data {
        let img_elem = ImageElement::new(bounds, data, FitMode::Contain);
        slide.add_element(SlideElement::Image(img_elem));
    }
}

/// Export deck to an OOXML `.pptx` container archive.
pub fn export_pptx(deck: &Deck) -> Result<Vec<u8>> {
    let mut builder = sex_archive::ArchiveBuilder::new(sex_archive::OutputFormat::Zip);

    let (emu_w, emu_h) = deck.slide_emu.unwrap_or(match deck.aspect_ratio {
        AspectRatio::Ratio16x9 => (12192000, 6858000),
        AspectRatio::Ratio16x10 => (12192000, 7620000),
        AspectRatio::Ratio4x3 => (9144000, 6858000),
        AspectRatio::Custom { width, height } => ((width * 9525.0) as u64, (height * 9525.0) as u64),
    });
    // Deck pixels to EMU on each axis, the inverse of the import, so positions come back.
    let (fx, fy) = (emu_w as f32 / deck.width().max(1.0), emu_h as f32 / deck.height().max(1.0));
    let sz_of = |px: f32| libm::roundf((px / px_per_pt(emu_h as f32, deck.height())) * 100.0).clamp(100.0, 400_000.0) as u32;
    let frame = |b: &Rect| (libm::roundf(b.x * fx) as i64, libm::roundf(b.y * fy) as i64, libm::roundf(b.w * fx).max(0.0) as i64, libm::roundf(b.h * fy).max(0.0) as i64);
    // Pictures go to ppt/media/imageN.EXT; (slide index, element index) -> (file, rId).
    let mut media: Vec<(usize, usize, String, &[u8])> = Vec::new();
    for (si, slide) in deck.slides.iter().enumerate() {
        for (ei, el) in slide.elements.iter().enumerate() {
            if let SlideElement::Image(img) = el {
                if img.data.is_empty() { continue; }
                let ext = image_ext(&img.data);
                media.push((si, ei, format!("image{}.{}", media.len() + 1, ext), &img.data));
            }
        }
    }

    // Charts go to ppt/charts/chartN.xml; (slide index, element index, N).
    let mut charts: Vec<(usize, usize, usize)> = Vec::new();
    for (si, slide) in deck.slides.iter().enumerate() {
        for (ei, el) in slide.elements.iter().enumerate() {
            if let SlideElement::Chart(_) = el {
                charts.push((si, ei, charts.len() + 1));
            }
        }
    }

    // 1. [Content_Types].xml
    let mut ct_defaults = String::new();
    let mut ct = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\n<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\n<Default Extension=\"xml\" ContentType=\"application/xml\"/>\n<Override PartName=\"/ppt/presentation.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml\"/>\n<Override PartName=\"/ppt/theme/theme1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.theme+xml\"/>\n<Override PartName=\"/ppt/slideMasters/slideMaster1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml\"/>\n<Override PartName=\"/ppt/slideLayouts/slideLayout1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml\"/>\n<Override PartName=\"/ppt/notesMasters/notesMaster1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml\"/>\n");
    for ext in ["png", "jpeg", "gif", "bmp", "bin"] {
        if media.iter().any(|m| m.2.ends_with(ext)) {
            let ct = if ext == "bin" { String::from("application/octet-stream") } else { format!("image/{ext}") };
            ct_push_default(&mut ct_defaults, ext, &ct);
        }
    }
    for i in 1..=deck.slide_count() {
        ct.push_str(&format!(
            "<Override PartName=\"/ppt/slides/slide{}.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slide+xml\"/>\n",
            i
        ));
        ct.push_str(&format!(
            "<Override PartName=\"/ppt/notesSlides/notesSlide{}.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml\"/>\n",
            i
        ));
    }
    for (_, _, n) in &charts {
        ct.push_str(&format!("<Override PartName=\"/ppt/charts/chart{n}.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.drawingml.chart+xml\"/>\n"));
    }
    let has_workbook = charts.iter().any(|(si, ei, _)| matches!(&deck.slides[*si].elements[*ei], SlideElement::Chart(c) if c.unchanged_source().is_some_and(|s| s.workbook.is_some())));
    if has_workbook {
        ct_push_default(&mut ct_defaults, "xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet");
    }
    ct.push_str(&ct_defaults);
    ct.push_str("</Types>");
    let ct_bytes = ct.into_bytes();
    let ct_len = ct_bytes.len() as u64;
    builder.add_file("[Content_Types].xml", ct_len, 0, sex_archive::VecReader::new(ct_bytes)).map_err(|_| Error::Io)?;

    // 2. _rels/.rels
    let root_rels = b"<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"ppt/presentation.xml\"/>\n</Relationships>";
    builder.add_file("_rels/.rels", root_rels.len() as u64, 0, &root_rels[..]).map_err(|_| Error::Io)?;

    // 3. ppt/presentation.xml
    let mut pres = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<p:presentation xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\n<p:sldMasterIdLst><p:sldMasterId id=\"2147483648\" r:id=\"rIdM\"/></p:sldMasterIdLst>\n<p:notesMasterIdLst><p:notesMasterId r:id=\"rIdN\"/></p:notesMasterIdLst>\n<p:sldIdLst>\n"
    );
    for i in 1..=deck.slide_count() {
        pres.push_str(&format!("<p:sldId id=\"{}\" r:id=\"rId{}\"/>\n", 255 + i, i));
    }
    pres.push_str(&format!("</p:sldIdLst>\n<p:sldSz cx=\"{emu_w}\" cy=\"{emu_h}\"/>\n<p:notesSz cx=\"{emu_h}\" cy=\"{emu_w}\"/>\n</p:presentation>"));
    let pres_bytes = pres.into_bytes();
    let pres_len = pres_bytes.len() as u64;
    builder.add_file("ppt/presentation.xml", pres_len, 0, sex_archive::VecReader::new(pres_bytes)).map_err(|_| Error::Io)?;

    // 4. ppt/_rels/presentation.xml.rels
    let mut pres_rels = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n");
    for i in 1..=deck.slide_count() {
        pres_rels.push_str(&format!(
            "<Relationship Id=\"rId{}\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide\" Target=\"slides/slide{}.xml\"/>\n",
            i, i
        ));
    }
    pres_rels.push_str(&format!(
        "<Relationship Id=\"rId{}\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme\" Target=\"theme/theme1.xml\"/>\n<Relationship Id=\"rIdM\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster\" Target=\"slideMasters/slideMaster1.xml\"/>\n<Relationship Id=\"rIdN\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster\" Target=\"notesMasters/notesMaster1.xml\"/>\n</Relationships>",
        deck.slide_count() + 1
    ));
    // A master, one blank layout and a notes master: PowerPoint refuses a file without them.
    for (path, xml) in master_parts(emu_w, emu_h) {
        builder.add_file(path, xml.len() as u64, 0, sex_archive::VecReader::new(xml.into_bytes())).map_err(|_| Error::Io)?;
    }
    let pres_rels_bytes = pres_rels.into_bytes();
    let pres_rels_len = pres_rels_bytes.len() as u64;
    builder.add_file("ppt/_rels/presentation.xml.rels", pres_rels_len, 0, sex_archive::VecReader::new(pres_rels_bytes)).map_err(|_| Error::Io)?;

    // 5. ppt/theme/theme1.xml with deck theme colors
    let pal = &deck.theme.palette;
    let theme_xml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<a:theme xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" name=\"{}\">\n<a:themeElements><a:clrScheme name=\"Burlesque\">\n<a:dk1><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:dk1>\n<a:lt1><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:lt1>\n<a:accent1><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:accent1>\n<a:accent2><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:accent2>\n</a:clrScheme></a:themeElements></a:theme>",
        deck.theme.name,
        pal.foreground.r(), pal.foreground.g(), pal.foreground.b(),
        pal.background.r(), pal.background.g(), pal.background.b(),
        pal.primary_accent.r(), pal.primary_accent.g(), pal.primary_accent.b(),
        pal.secondary_accent.r(), pal.secondary_accent.g(), pal.secondary_accent.b()
    );
    let theme_bytes = theme_xml.into_bytes();
    let theme_len = theme_bytes.len() as u64;
    builder.add_file("ppt/theme/theme1.xml", theme_len, 0, sex_archive::VecReader::new(theme_bytes)).map_err(|_| Error::Io)?;

    // 6. Slides & notes
    for (i, slide) in deck.slides.iter().enumerate() {
        let slide_num = i + 1;

        // Transition tag
        let trans_tag = match slide.transition {
            Transition::Dissolve => "<p:transition><p:dissolve/></p:transition>\n",
            Transition::PushLeft => "<p:transition><p:push dir=\"l\"/></p:transition>\n",
            Transition::PushRight => "<p:transition><p:push dir=\"r\"/></p:transition>\n",
            Transition::WipeRight => "<p:transition><p:wipe dir=\"r\"/></p:transition>\n",
            Transition::ZoomIn => "<p:transition><p:zoom/></p:transition>\n",
            Transition::Fade => "<p:transition><p:fade/></p:transition>\n",
            _ => "",
        };

        let mut slide_xml = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<p:sld xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\n<p:cSld><p:spTree>\n<p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>\n<p:grpSpPr><a:xfrm><a:off x=\"0\" y=\"0\"/><a:ext cx=\"0\" cy=\"0\"/></a:xfrm></p:grpSpPr>\n"
        );

        let mut sp_id = 2;

        let title_in_elements = slide.elements.iter().any(|el| {
            if let SlideElement::TextBox(tb) = el {
                tb.plain_text().contains(&slide.title)
            } else {
                false
            }
        });
        if !slide.title.is_empty() && !title_in_elements {
            let (off_x, off_y, ext_x, ext_y) = frame(&Rect::new(80.0, 60.0, deck.width() - 160.0, 120.0));
            let pal = &deck.theme.palette;
            slide_xml.push_str(&format!(
                "<p:sp><p:nvSpPr><p:cNvPr id=\"{}\" name=\"Title {}\"/><p:cNvSpPr><a:spLocks noGrp=\"1\"/></p:cNvSpPr><p:nvPr><p:ph type=\"title\"/></p:nvPr></p:nvSpPr>\n<p:spPr><a:xfrm><a:off x=\"{}\" y=\"{}\"/><a:ext cx=\"{}\" cy=\"{}\"/></a:xfrm></p:spPr>\n<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:pPr algn=\"ctr\"/><a:r><a:rPr sz=\"4400\" b=\"1\"><a:solidFill><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:solidFill></a:rPr><a:t>{}</a:t></a:r></a:p></p:txBody></p:sp>\n",
                sp_id, sp_id, off_x, off_y, ext_x, ext_y,
                pal.foreground.r(), pal.foreground.g(), pal.foreground.b(),
                escape_xml(&slide.title)
            ));
            sp_id += 1;
        }

        for (ei, elem) in slide.elements.iter().enumerate() {
            match elem {
                SlideElement::Image(img) => {
                    let Some(k) = media.iter().position(|m| m.0 == i && m.1 == ei) else { continue };
                    let (off_x, off_y, ext_x, ext_y) = frame(&img.bounds);
                    slide_xml.push_str(&format!(
                        "<p:pic><p:nvPicPr><p:cNvPr id=\"{}\" name=\"Picture {}\"/><p:cNvPicPr><a:picLocks noChangeAspect=\"1\"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>\n<p:blipFill><a:blip r:embed=\"rIdImg{}\"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>\n<p:spPr><a:xfrm><a:off x=\"{}\" y=\"{}\"/><a:ext cx=\"{}\" cy=\"{}\"/></a:xfrm><a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom></p:spPr></p:pic>\n",
                        sp_id, sp_id, k + 1, off_x, off_y, ext_x, ext_y
                    ));
                    sp_id += 1;
                }
                SlideElement::Chart(ch) => {
                    let Some(k) = charts.iter().find(|c| c.0 == i && c.1 == ei).map(|c| c.2) else { continue };
                    let (off_x, off_y, ext_x, ext_y) = frame(&ch.bounds);
                    slide_xml.push_str(&format!(
                        "<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id=\"{}\" name=\"Chart {}\"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>\n<p:xfrm><a:off x=\"{}\" y=\"{}\"/><a:ext cx=\"{}\" cy=\"{}\"/></p:xfrm>\n<a:graphic><a:graphicData uri=\"http://schemas.openxmlformats.org/drawingml/2006/chart\"><c:chart xmlns:c=\"http://schemas.openxmlformats.org/drawingml/2006/chart\" r:id=\"rIdCh{}\"/></a:graphicData></a:graphic></p:graphicFrame>\n",
                        sp_id, sp_id, off_x, off_y, ext_x, ext_y, k
                    ));
                    sp_id += 1;
                }
                SlideElement::TextBox(tb) => {
                    let (off_x, off_y, ext_x, ext_y) = frame(&tb.bounds);

                    slide_xml.push_str(&format!(
                        "<p:sp><p:nvSpPr><p:cNvPr id=\"{}\" name=\"TextBox {}\"/><p:cNvSpPr txBox=\"1\"/><p:nvPr/></p:nvSpPr>\n<p:spPr><a:xfrm><a:off x=\"{}\" y=\"{}\"/><a:ext cx=\"{}\" cy=\"{}\"/></a:xfrm></p:spPr>\n<p:txBody><a:bodyPr/><a:lstStyle/>\n",
                        sp_id, sp_id, off_x, off_y, ext_x, ext_y
                    ));
                    sp_id += 1;

                    for p in &tb.paragraphs {
                        let lvl_attr = if p.bullet_level > 0 { format!(" lvl=\"{}\"", p.bullet_level.saturating_sub(1)) } else { String::new() };
                        let algn = match p.alignment { TextAlign::Center => " algn=\"ctr\"", TextAlign::Right => " algn=\"r\"", TextAlign::Justify => " algn=\"just\"", _ => "" };
                        slide_xml.push_str(&format!("<a:p><a:pPr{}{}/>", lvl_attr, algn));
                        for r in &p.runs {
                            let bold_attr = if r.bold { " b=\"1\"" } else { "" };
                            let italic_attr = if r.italic { " i=\"1\"" } else { "" };
                            let sz_attr = format!(" sz=\"{}\"", sz_of(r.font_size));
                            let clr_tag = if let Some(c) = r.color {
                                format!("<a:solidFill><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:solidFill>", c.r(), c.g(), c.b())
                            } else {
                                String::new()
                            };
                            let escaped = escape_xml(&r.text);
                            slide_xml.push_str(&format!(
                                "<a:r><a:rPr{}{}{}>{}</a:rPr><a:t>{}</a:t></a:r>",
                                sz_attr, bold_attr, italic_attr, clr_tag, escaped
                            ));
                        }
                        slide_xml.push_str("</a:p>\n");
                    }
                    slide_xml.push_str("</p:txBody></p:sp>\n");
                }
                SlideElement::Shape(s) => {
                    let (off_x, off_y, ext_x, ext_y) = frame(&s.bounds);

                    let prst = match s.kind {
                        ShapeKind::RoundedRect { .. } => "roundRect",
                        ShapeKind::Ellipse => "ellipse",
                        ShapeKind::Line => "line",
                        ShapeKind::Arrow => "rightArrow",
                        _ => "rect",
                    };

                    let fill_tag = if let Some(fill) = s.fill {
                        format!("<a:solidFill><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:solidFill>", fill.r(), fill.g(), fill.b())
                    } else {
                        String::new()
                    };

                    let stroke_tag = if let Some(st) = s.stroke {
                        format!(
                            "<a:ln w=\"{}\"><a:solidFill><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:solidFill></a:ln>",
                            libm::roundf(st.width * fx).max(0.0) as u64,
                            st.color.r(), st.color.g(), st.color.b()
                        )
                    } else {
                        String::new()
                    };

                    if matches!(s.kind, ShapeKind::Line) {
                        slide_xml.push_str(&format!(
                            "<p:cxnSp><p:nvCxnSpPr><p:cNvPr id=\"{}\" name=\"Connector {}\"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>\n<p:spPr><a:xfrm><a:off x=\"{}\" y=\"{}\"/><a:ext cx=\"{}\" cy=\"{}\"/></a:xfrm><a:prstGeom prst=\"line\"><a:avLst/></a:prstGeom>{}</p:spPr>\n</p:cxnSp>\n",
                            sp_id, sp_id, off_x, off_y, ext_x, ext_y, stroke_tag
                        ));
                    } else {
                    slide_xml.push_str(&format!(
                        "<p:sp><p:nvSpPr><p:cNvPr id=\"{}\" name=\"Shape {}\"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>\n<p:spPr><a:xfrm><a:off x=\"{}\" y=\"{}\"/><a:ext cx=\"{}\" cy=\"{}\"/></a:xfrm><a:prstGeom prst=\"{}\"><a:avLst/></a:prstGeom>{}{}</p:spPr>\n</p:sp>\n",
                        sp_id, sp_id, off_x, off_y, ext_x, ext_y, prst, fill_tag, stroke_tag
                    ));
                    }
                    sp_id += 1;
                }
                SlideElement::Table(t) => {
                    let (off_x, off_y, ext_x, ext_y) = frame(&t.bounds);

                    slide_xml.push_str(&format!(
                        "<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id=\"{}\" name=\"Table {}\"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>\n<p:xfrm><a:off x=\"{}\" y=\"{}\"/><a:ext cx=\"{}\" cy=\"{}\"/></p:xfrm>\n<a:graphic><a:graphicData uri=\"http://schemas.openxmlformats.org/drawingml/2006/table\">\n<a:tbl><a:tblPr/><a:tblGrid>",
                        sp_id, sp_id, off_x, off_y, ext_x, ext_y
                    ));
                    sp_id += 1;

                    let col_w = (ext_x / t.cols.max(1) as i64).max(1000);
                    for _ in 0..t.cols {
                        slide_xml.push_str(&format!("<a:gridCol w=\"{}\"/>", col_w));
                    }
                    slide_xml.push_str("</a:tblGrid>\n");

                    for row in &t.cells {
                        slide_xml.push_str("<a:tr h=\"370840\">");
                        for cell in row {
                            let esc = escape_xml(&cell.text);
                            let bold_attr = if cell.bold { " b=\"1\"" } else { "" };
                            slide_xml.push_str(&format!(
                                "<a:tc><a:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr{}><a:solidFill><a:srgbClr val=\"FFFFFF\"/></a:solidFill></a:rPr><a:t>{}</a:t></a:r></a:p></a:txBody></a:tc>",
                                bold_attr, esc
                            ));
                        }
                        slide_xml.push_str("</a:tr>\n");
                    }
                    slide_xml.push_str("</a:tbl></a:graphicData></a:graphic></p:graphicFrame>\n");
                }
                _ => {}
            }
        }

        slide_xml.push_str("</p:spTree></p:cSld>\n");
        slide_xml.push_str(trans_tag);
        slide_xml.push_str("</p:sld>");

        let slide_bytes = slide_xml.into_bytes();
        let slide_len = slide_bytes.len() as u64;
        let slide_path = format!("ppt/slides/slide{}.xml", slide_num);
        builder.add_file(&slide_path, slide_len, 0, sex_archive::VecReader::new(slide_bytes)).map_err(|_| Error::Io)?;

        // Slide rels -> notesSlide
        let notes_rel = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide\" Target=\"../notesSlides/notesSlide{}.xml\"/>\n<Relationship Id=\"rIdL\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout\" Target=\"../slideLayouts/slideLayout1.xml\"/>\n{}</Relationships>",
            slide_num,
            media.iter().enumerate().filter(|(_, m)| m.0 == i).map(|(k, m)| format!("<Relationship Id=\"rIdImg{}\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/image\" Target=\"../media/{}\"/>\n", k + 1, m.2)).collect::<String>()
                + &charts.iter().filter(|c| c.0 == i).map(|c| format!("<Relationship Id=\"rIdCh{}\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart\" Target=\"../charts/chart{}.xml\"/>\n", c.2, c.2)).collect::<String>()
        );
        let notes_rel_bytes = notes_rel.into_bytes();
        let notes_rel_len = notes_rel_bytes.len() as u64;
        let notes_rel_path = format!("ppt/slides/_rels/slide{}.xml.rels", slide_num);
        builder.add_file(&notes_rel_path, notes_rel_len, 0, sex_archive::VecReader::new(notes_rel_bytes)).map_err(|_| Error::Io)?;

        // notesSlide{i}.xml
        let note_text = escape_xml(slide.notes());
        let notes_slide_xml = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<p:notes xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\n<p:cSld><p:spTree>\n<p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>\n<p:sp><p:nvSpPr><p:cNvPr id=\"2\" name=\"Notes\"/><p:cNvSpPr><a:spLocks noGrp=\"1\"/></p:cNvSpPr><p:nvPr><p:ph type=\"body\" idx=\"1\"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>{}</p:txBody></p:sp>\n</p:spTree></p:cSld>\n</p:notes>",
            slide.notes().split('\n').map(|l| format!("<a:p><a:r><a:t>{}</a:t></a:r></a:p>", escape_xml(l))).collect::<String>()
        );
        let _ = &note_text;
        let notes_rels = format!("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster\" Target=\"../notesMasters/notesMaster1.xml\"/>\n<Relationship Id=\"rId2\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide\" Target=\"../slides/slide{slide_num}.xml\"/>\n</Relationships>");
        let nr_path = format!("ppt/notesSlides/_rels/notesSlide{}.xml.rels", slide_num);
        builder.add_file(&nr_path, notes_rels.len() as u64, 0, sex_archive::VecReader::new(notes_rels.into_bytes())).map_err(|_| Error::Io)?;
        let notes_slide_bytes = notes_slide_xml.into_bytes();
        let notes_slide_len = notes_slide_bytes.len() as u64;
        let notes_slide_path = format!("ppt/notesSlides/notesSlide{}.xml", slide_num);
        builder.add_file(&notes_slide_path, notes_slide_len, 0, sex_archive::VecReader::new(notes_slide_bytes)).map_err(|_| Error::Io)?;
    }

    // Chart parts: the file's own part while its numbers are unchanged, else written fresh.
    let accents = (deck.theme.palette.primary_accent, deck.theme.palette.secondary_accent);
    for (si, ei, n) in &charts {
        let SlideElement::Chart(ch) = &deck.slides[*si].elements[*ei] else { continue };
        let (xml, workbook) = match ch.unchanged_source() {
            Some(src) => (src.xml.clone(), src.workbook.as_deref()),
            None => (crate::chart::chart_xml(&ch.data, accents), None),
        };
        if let Some(book) = workbook {
            let rid = rel_ids(&xml).into_iter().next().unwrap_or_else(|| String::from("rId1"));
            let rels = format!("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Id=\"{}\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/package\" Target=\"../embeddings/Workbook{n}.xlsx\"/></Relationships>", escape_xml(&rid));
            builder.add_file(&format!("ppt/charts/_rels/chart{n}.xml.rels"), rels.len() as u64, 0, sex_archive::VecReader::new(rels.into_bytes())).map_err(|_| Error::Io)?;
            builder.add_file(&format!("ppt/embeddings/Workbook{n}.xlsx"), book.len() as u64, 0, sex_archive::VecReader::new(book.to_vec())).map_err(|_| Error::Io)?;
        }
        builder.add_file(&format!("ppt/charts/chart{n}.xml"), xml.len() as u64, 0, sex_archive::VecReader::new(xml.into_bytes())).map_err(|_| Error::Io)?;
    }

    for m in &media {
        let path = format!("ppt/media/{}", m.2);
        builder.add_file(&path, m.3.len() as u64, 0, sex_archive::VecReader::new(m.3.to_vec())).map_err(|_| Error::Io)?;
    }

    let mut out = Vec::new();
    builder.write(&mut out, &mut sex_archive::no_progress).map_err(|_| Error::Io)?;
    Ok(out)
}

fn ct_push_default(out: &mut String, ext: &str, ct: &str) {
    out.push_str(&format!("<Default Extension=\"{ext}\" ContentType=\"{ct}\"/>\n"));
}

/// The picture's file kind from its first bytes.
fn image_ext(data: &[u8]) -> &'static str {
    if data.starts_with(b"\x89PNG") { "png" } else if data.starts_with(&[0xFF, 0xD8]) { "jpeg" } else if data.starts_with(b"GIF8") { "gif" } else if data.starts_with(b"BM") { "bmp" } else { "bin" }
}

/// The smallest slide master, blank layout and notes master PowerPoint accepts.
fn master_parts(emu_w: u64, emu_h: u64) -> Vec<(&'static str, String)> {
    const NS: &str = "xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\"";
    const HEAD: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n";
    const TREE: &str = "<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>";
    const CLR: &str = "<p:clrMap bg1=\"lt1\" tx1=\"dk1\" bg2=\"lt2\" tx2=\"dk2\" accent1=\"accent1\" accent2=\"accent2\" accent3=\"accent3\" accent4=\"accent4\" accent5=\"accent5\" accent6=\"accent6\" hlink=\"hlink\" folHlink=\"folHlink\"/>";
    const REL: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    let rels = |body: &str| format!("{HEAD}<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">{body}</Relationships>");
    let _ = (emu_w, emu_h);
    alloc::vec![
        ("ppt/slideMasters/slideMaster1.xml", format!("{HEAD}<p:sldMaster {NS}>{TREE}{CLR}<p:sldLayoutIdLst><p:sldLayoutId id=\"2147483649\" r:id=\"rId1\"/></p:sldLayoutIdLst></p:sldMaster>")),
        ("ppt/slideMasters/_rels/slideMaster1.xml.rels", rels(&format!("<Relationship Id=\"rId1\" Type=\"{REL}/slideLayout\" Target=\"../slideLayouts/slideLayout1.xml\"/><Relationship Id=\"rId2\" Type=\"{REL}/theme\" Target=\"../theme/theme1.xml\"/>"))),
        ("ppt/slideLayouts/slideLayout1.xml", format!("{HEAD}<p:sldLayout {NS} type=\"blank\" preserve=\"1\">{TREE}<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>")),
        ("ppt/slideLayouts/_rels/slideLayout1.xml.rels", rels(&format!("<Relationship Id=\"rId1\" Type=\"{REL}/slideMaster\" Target=\"../slideMasters/slideMaster1.xml\"/>"))),
        ("ppt/notesMasters/notesMaster1.xml", format!("{HEAD}<p:notesMaster {NS}>{TREE}{CLR}</p:notesMaster>")),
        ("ppt/notesMasters/_rels/notesMaster1.xml.rels", rels(&format!("<Relationship Id=\"rId1\" Type=\"{REL}/theme\" Target=\"../theme/theme1.xml\"/>"))),
    ]
}

fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(c),
        }
    }
    out
}

/// What [`roundtrip_selftest`] found: counts after the round trip and the furthest any
/// element moved (deck pixels).
#[derive(Clone, Debug, PartialEq)]
pub struct RoundtripReport { pub slides: usize, pub text_boxes: usize, pub shapes: usize, pub lines: usize, pub tables: usize, pub pictures: usize, pub notes: usize, pub moved_px: f32, pub bytes: usize, pub charts: usize }

/// A 2x2 RGB PNG for the self test's picture.
const SELFTEST_PNG: [u8; 71] = [0x89,0x50,0x4e,0x47,0x0d,0x0a,0x1a,0x0a,0x00,0x00,0x00,0x0d,0x49,0x48,0x44,0x52,0x00,0x00,0x00,0x02,0x00,0x00,0x00,0x02,0x08,0x02,0x00,0x00,0x00,0xfd,0xd4,0x9a,0x73,0x00,0x00,0x00,0x0e,0x49,0x44,0x41,0x54,0x78,0x9c,0x63,0xf8,0xcf,0xc0,0xc0,0x00,0xc3,0x00,0x17,0xf5,0x02,0xfe,0x7e,0x5e,0xb2,0x98,0x00,0x00,0x00,0x00,0x49,0x45,0x4e,0x44,0xae,0x42,0x60,0x82];

/// Builds a two-slide deck with every kind of element Burlesque writes to PowerPoint,
/// saves it as .pptx, opens that again and checks nothing was lost or moved. Burlesque
/// runs it for `--pptx-selftest` (the x17 check of megawave 6 P10).
pub fn roundtrip_selftest() -> core::result::Result<RoundtripReport, String> {
    let mut deck = Deck::new(AspectRatio::Ratio16x9);
    {
        let s = deck.add_slide(SlideLayout::Blank);
        s.elements.clear();
        let mut tb = TextBox::new(Rect::new(120.0, 90.0, 900.0, 160.0));
        let mut p = Paragraph::new();
        p.alignment = TextAlign::Center;
        p.push_run(TextRun::plain("Round trip", 48.0).bold());
        p.push_run(TextRun::plain(" in italic", 32.0).italic().with_color(Color::rgb(0x92, 0xD0, 0x50)));
        tb.paragraphs.push(p);
        s.add_element(SlideElement::TextBox(tb));
        s.add_element(SlideElement::Shape(Shape { kind: ShapeKind::Ellipse, bounds: Rect::new(1200.0, 300.0, 240.0, 240.0), fill: Some(Color::rgb(200, 30, 90)), stroke: None, magic_key: None }));
        s.add_element(SlideElement::Shape(Shape { kind: ShapeKind::Line, bounds: Rect::new(100.0, 700.0, 800.0, 0.0), fill: None, stroke: Some(StrokeStyle { color: Color::BLACK, width: 4.0 }), magic_key: None }));
        s.add_element(SlideElement::Image(ImageElement::new(Rect::new(1300.0, 700.0, 200.0, 200.0), SELFTEST_PNG.to_vec(), FitMode::Contain)));
        s.set_speaker_notes("First notes");
    }
    {
        let s = deck.add_slide(SlideLayout::Blank);
        s.elements.clear();
        let mut t = TableElement::new(Rect::new(200.0, 200.0, 1200.0, 400.0), 2, 3);
        for (r, row) in t.cells.iter_mut().enumerate() { for (c, cell) in row.iter_mut().enumerate() { cell.text = format!("r{r}c{c}"); } }
        s.add_element(SlideElement::Table(t));
        let mut sales = crate::chart::ChartSeries::new("Sales", alloc::vec![8.2, 3.2, 1.4, 1.2]);
        sales.color = Some(Color::rgb(0x1F, 0x77, 0xB4));
        let mut costs = crate::chart::ChartSeries::new("Costs", alloc::vec![4.0, 2.5, 1.0, 0.5]);
        costs.color = Some(Color::rgb(0xD6, 0x27, 0x28));
        let cats = ["Q1", "Q2", "Q3", "Q4"].iter().map(|c| String::from(*c)).collect();
        let mut chart = crate::chart::ChartElement::new(Rect::new(200.0, 640.0, 900.0, 380.0), crate::chart::ChartKind::Column, cats, alloc::vec![sales, costs]);
        chart.data.title = Some(String::from("Quarter"));
        s.add_element(SlideElement::Chart(chart));
        s.set_speaker_notes("Second notes");
    }
    let bytes = deck.export_pptx().map_err(|e| format!("save: {e:?}"))?;
    let back = Deck::open_pptx(&bytes).map_err(|e| format!("open: {e:?}"))?;
    let mut r = RoundtripReport { slides: back.slide_count(), text_boxes: 0, shapes: 0, lines: 0, tables: 0, pictures: 0, notes: 0, moved_px: 0.0, bytes: bytes.len(), charts: 0 };
    if back.slide_count() != 2 { return Err(format!("{} slides came back, not 2", back.slide_count())); }
    for (a, b) in deck.slides.iter().zip(&back.slides) {
        if !b.notes().is_empty() { r.notes += 1; }
        if a.notes() != b.notes() { return Err(format!("notes {:?} came back as {:?}", a.notes(), b.notes())); }
        for ea in &a.elements {
            let kind = core::mem::discriminant(ea);
            let Some(eb) = b.elements.iter().find(|e| core::mem::discriminant(*e) == kind && match (ea, e) { (SlideElement::Shape(x), SlideElement::Shape(y)) => core::mem::discriminant(&x.kind) == core::mem::discriminant(&y.kind), _ => true }) else {
                return Err(format!("an element was lost: {:?}", kind));
            };
            let (pa, pb) = (ea.bounds(), eb.bounds());
            let d = libm::fabsf(pa.x - pb.x).max(libm::fabsf(pa.y - pb.y)).max(libm::fabsf(pa.w - pb.w)).max(libm::fabsf(pa.h - pb.h));
            r.moved_px = r.moved_px.max(d);
            match eb {
                SlideElement::TextBox(t) => {
                    r.text_boxes += 1;
                    let runs: Vec<&TextRun> = t.paragraphs.iter().flat_map(|p| p.runs.iter()).collect();
                    let ok = runs.len() == 2 && runs[0].bold && runs[1].italic && runs[1].color == Some(Color::rgb(0x92, 0xD0, 0x50))
                        && libm::fabsf(runs[0].font_size - 48.0) < 0.5 && t.paragraphs[0].alignment == TextAlign::Center;
                    if !ok { return Err(String::from("text formatting changed")); }
                }
                SlideElement::Shape(s) if matches!(s.kind, ShapeKind::Line) => r.lines += 1,
                SlideElement::Shape(_) => r.shapes += 1,
                SlideElement::Table(t) => { r.tables += 1; if t.cells[1][2].text != "r1c2" { return Err(String::from("table text changed")); } }
                SlideElement::Image(i) => { r.pictures += 1; if i.data != SELFTEST_PNG { return Err(String::from("picture bytes changed")); } }
                SlideElement::Chart(c) => {
                    r.charts += 1;
                    let SlideElement::Chart(was) = ea else { return Err(String::from("chart kind changed")) };
                    if c.data != was.data { return Err(String::from("chart numbers changed")); }
                }
                _ => {}
            }
        }
    }
    if r.moved_px > 1.0 { return Err(format!("an element moved {:.1} px", r.moved_px)); }
    Ok(r)
}

#[cfg(test)]
mod roundtrip_tests {
    use super::*;

    #[test]
    fn selftest_keeps_everything_in_place() {
        let r = roundtrip_selftest().unwrap();
        assert_eq!((r.slides, r.text_boxes, r.shapes, r.lines, r.tables, r.pictures, r.notes, r.charts), (2, 1, 1, 1, 1, 1, 2, 1), "{r:?}");
    }

    /// The deck PowerPoint itself makes: a master and a layout listed in the
    /// presentation's relationships before the slides, slides listed out of file order,
    /// and a title placeholder whose position is only in the layout.
    #[test]
    fn slide_order_masters_and_placeholders_from_the_layout() {
        let ns = "xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\"";
        let rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
        let slide = |text: &str| format!("<p:sld {ns}><p:cSld><p:spTree><p:sp><p:nvSpPr><p:cNvPr id=\"2\" name=\"T\"/><p:cNvSpPr/><p:nvPr><p:ph type=\"title\"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:p><a:r><a:t>{text}</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>");
        let files: Vec<(&str, String)> = alloc::vec![
            ("ppt/presentation.xml", format!("<p:presentation {ns}><p:sldMasterIdLst><p:sldMasterId id=\"2147483648\" r:id=\"rId1\"/></p:sldMasterIdLst><p:sldIdLst><p:sldId id=\"256\" r:id=\"rId3\"/><p:sldId id=\"257\" r:id=\"rId2\"/></p:sldIdLst><p:sldSz cx=\"9144000\" cy=\"6858000\"/></p:presentation>")),
            ("ppt/_rels/presentation.xml.rels", format!("<Relationships><Relationship Id=\"rId1\" Type=\"{rel}/slideMaster\" Target=\"slideMasters/slideMaster1.xml\"/><Relationship Id=\"rId2\" Type=\"{rel}/slide\" Target=\"slides/slide1.xml\"/><Relationship Id=\"rId3\" Type=\"{rel}/slide\" Target=\"slides/slide2.xml\"/></Relationships>")),
            ("ppt/slides/slide1.xml", slide("Second")),
            ("ppt/slides/slide2.xml", slide("First")),
            ("ppt/slides/_rels/slide1.xml.rels", format!("<Relationships><Relationship Id=\"rId1\" Type=\"{rel}/slideLayout\" Target=\"../slideLayouts/slideLayout1.xml\"/></Relationships>")),
            ("ppt/slides/_rels/slide2.xml.rels", format!("<Relationships><Relationship Id=\"rId1\" Type=\"{rel}/slideLayout\" Target=\"../slideLayouts/slideLayout1.xml\"/></Relationships>")),
            ("ppt/slideLayouts/slideLayout1.xml", format!("<p:sldLayout {ns}><p:cSld><p:spTree><p:sp><p:nvSpPr><p:cNvPr id=\"2\" name=\"T\"/><p:cNvSpPr/><p:nvPr><p:ph type=\"title\"/></p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x=\"457200\" y=\"274638\"/><a:ext cx=\"8229600\" cy=\"1143000\"/></a:xfrm></p:spPr></p:sp></p:spTree></p:cSld></p:sldLayout>")),
        ];
        let mut b = sex_archive::ArchiveBuilder::new(sex_archive::OutputFormat::Zip);
        for (n, x) in &files { b.add_file(n, x.len() as u64, 0, sex_archive::VecReader::new(x.clone().into_bytes())).unwrap(); }
        let mut zip = Vec::new();
        b.write(&mut zip, &mut sex_archive::no_progress).unwrap();
        let deck = import_pptx(&zip).unwrap();
        assert_eq!(deck.slide_count(), 2, "the master is not a slide");
        assert_eq!(deck.slides[0].title, "First", "sldIdLst order, by r:id");
        assert_eq!(deck.slides[1].title, "Second");
        let SlideElement::TextBox(tb) = &deck.slides[0].elements[0] else { panic!() };
        // 457200 EMU of 9144000 on a 1440 px wide 4:3 deck.
        assert!((tb.bounds.x - 72.0).abs() < 0.5 && (tb.bounds.w - 1296.0).abs() < 0.5, "{:?}", tb.bounds);
        assert_eq!(deck.slide_emu, Some((9144000, 6858000)));
        // And it saves back at the same size with the title where it was.
        let again = import_pptx(&deck.export_pptx().unwrap()).unwrap();
        assert_eq!(again.slide_emu, Some((9144000, 6858000)));
        let SlideElement::TextBox(t2) = &again.slides[0].elements[0] else { panic!() };
        assert!((t2.bounds.x - tb.bounds.x).abs() < 0.5 && (t2.bounds.y - tb.bounds.y).abs() < 0.5);
    }
}
