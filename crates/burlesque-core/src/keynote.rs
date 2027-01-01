// SPDX-License-Identifier: GPL-3.0-only
//! Apple Keynote (`.key`) offline bundle importer.
//!
//! Supports:
//! - Modern iWork '13–14 `.key` ZIP archives containing `Index/Document.iwa`,
//!   `Index/Slide*.iwa`, `Index/Metadata.iwa` (Snappy-framed IWA protobuf streams)
//! - Legacy iWork '09 `.key` ZIP archives containing `index.apxl` / `index.apxl.gz`
//! - Metadata extraction from `Metadata/Properties.plist`
//! - Embedded slide media (`Data/*`) and preview fallback (`preview.jpg`,
//!   `preview-web.jpg`, `QuickLook/Thumbnail.jpg`, `QuickLook/Preview.jpg`)
//!   decoded via `sex-image`

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use sex_canvas::Rect;

use crate::deck::{AspectRatio, Deck, Slide};
use crate::elements::{FitMode, ImageElement, Paragraph, SlideElement, TextBox, TextRun};
use crate::layout::SlideLayout;
use crate::pptx::{
    push_decoded_entities, xml_attr, xml_local_name, ArchiveReader, XmlEvent, XmlScanner,
    MAX_ARCHIVE_MEMBER_BYTES, MAX_SLIDES,
};
use crate::{Error, Result};

/// Maximum extracted text blocks per slide to prevent pathological memory growth.
const MAX_TEXT_FRAGMENTS_PER_UNIT: usize = 256;
/// Maximum protobuf recursion depth for IWA extraction.
const MAX_PROTO_DEPTH: usize = 16;

/// Summary of what the Keynote importer recovered from a `.key` archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeynoteImportStats {
    pub slide_count: usize,
    pub text_slides: usize,
    pub extracted_images: usize,
    pub used_preview_fallback: bool,
}

/// Import an Apple Keynote `.key` bundle from raw bytes.
pub fn import_keynote(bytes: &[u8]) -> Result<Deck> {
    let (deck, _) = import_keynote_with_stats(bytes)?;
    Ok(deck)
}

/// Import an Apple Keynote `.key` bundle and return extraction diagnostics.
pub fn import_keynote_with_stats(bytes: &[u8]) -> Result<(Deck, KeynoteImportStats)> {
    let mut archive = ArchiveReader::open(bytes)?;

    if !looks_like_keynote_bundle(&archive) {
        return Err(Error::InvalidFormat);
    }

    let mut total_extracted = 0usize;
    let mut deck = Deck::new(AspectRatio::Ratio16x9);

    // 1. Metadata/Properties.plist
    if let Some(plist_bytes) =
        archive.extract_borrowed("Metadata/Properties.plist", &mut total_extracted)
    {
        if let Ok(plist_str) = core::str::from_utf8(plist_bytes) {
            parse_properties_plist(plist_str, &mut deck);
        }
    }

    // Optional Index/Metadata.iwa title/author hints
    if let Some(meta_iwa) = archive.extract_borrowed("Index/Metadata.iwa", &mut total_extracted) {
        let meta_texts = extract_iwa_strings(meta_iwa);
        if deck.metadata.title.is_empty() {
            if let Some(first) = meta_texts.first() {
                if first.len() <= 120 {
                    deck.metadata.title = first.clone();
                }
            }
        }
    }

    // 2. Legacy iWork '09 index.apxl / index.apxl.gz
    let mut apxl_loaded = false;
    if let Some(apxl_bytes) = archive.extract_owned("index.apxl", &mut total_extracted) {
        if let Ok(apxl_str) = core::str::from_utf8(&apxl_bytes) {
            apxl_loaded =
                parse_apxl_into_deck(apxl_str, &mut archive, &mut total_extracted, &mut deck);
        }
    } else if let Some(apxl_gz) = archive.extract_owned("index.apxl.gz", &mut total_extracted) {
        if let Some(inflated) = decompress_gzip(&apxl_gz) {
            if let Ok(apxl_str) = core::str::from_utf8(&inflated) {
                apxl_loaded =
                    parse_apxl_into_deck(apxl_str, &mut archive, &mut total_extracted, &mut deck);
            }
        }
    }

    // 3. Modern IWA slide files: Index/Slide*.iwa (excluding master/theme)
    if !apxl_loaded {
        let mut slide_iwa_indices: Vec<usize> = (0..archive.entry_count())
            .filter(|&i| !archive.entry_is_dir(i) && is_slide_iwa_path(archive.entry_path(i)))
            .collect();
        slide_iwa_indices
            .sort_by(|&a, &b| natural_cmp(archive.entry_path(a), archive.entry_path(b)));
        slide_iwa_indices.truncate(MAX_SLIDES);

        let deck_w = deck.width();
        let deck_h = deck.height();
        let mut iwa_buf = Vec::new();
        let mut texts_buf = Vec::new();
        for (idx, entry_idx) in slide_iwa_indices.into_iter().enumerate() {
            if let Some(iwa_bytes) =
                archive.extract_by_index_borrowed(entry_idx, &mut total_extracted)
            {
                texts_buf.clear();
                extract_iwa_strings_into(iwa_bytes, &mut iwa_buf, &mut texts_buf);
                if !texts_buf.is_empty() {
                    let slide = build_slide_from_texts(
                        (idx + 1) as u64,
                        &texts_buf,
                        deck_w,
                        deck_h,
                        idx == 0,
                    );
                    deck.slides.push(slide);
                }
            }
        }

        // 4. Fallback/primary Index/Document.iwa
        if deck.slides.is_empty() {
            if let Some(doc_iwa) =
                archive.extract_borrowed("Index/Document.iwa", &mut total_extracted)
            {
                let groups = extract_iwa_slide_groups(doc_iwa);
                for (idx, texts) in groups.into_iter().take(MAX_SLIDES).enumerate() {
                    if !texts.is_empty() {
                        let slide = build_slide_from_texts(
                            (idx + 1) as u64,
                            &texts,
                            deck_w,
                            deck_h,
                            idx == 0,
                        );
                        deck.slides.push(slide);
                    }
                }
            }
        }
    }

    let text_slides = deck.slides.len();

    // 5. Embedded images from Data/* (direct index lookup, zero path clones)
    let mut data_img_indices: Vec<usize> = (0..archive.entry_count())
        .filter(|&i| !archive.entry_is_dir(i) && is_keynote_data_image(archive.entry_path(i)))
        .collect();
    data_img_indices.sort_by(|&a, &b| natural_cmp(archive.entry_path(a), archive.entry_path(b)));
    data_img_indices.truncate(64);

    let mut decoded_data_images: Vec<Vec<u8>> = Vec::new();
    for entry_idx in data_img_indices {
        if let Some(img_bytes) = archive.extract_by_index_owned(entry_idx, &mut total_extracted) {
            if sex_image::decode(&img_bytes, &sex_image::Limits::PHOTO).is_ok() {
                decoded_data_images.push(img_bytes);
            }
        }
    }

    let mut extracted_images = 0usize;
    let w = deck.width();
    let h = deck.height();

    if !decoded_data_images.is_empty() {
        if deck.slides.is_empty() {
            for (idx, img_bytes) in decoded_data_images.into_iter().enumerate() {
                let mut slide = Slide::new((idx + 1) as u64, SlideLayout::Blank);
                if idx == 0 && !deck.metadata.title.is_empty() {
                    slide.title = deck.metadata.title.clone();
                } else {
                    slide.title = format!("Slide {}", idx + 1);
                }
                let img = ImageElement::new(
                    Rect::new(w * 0.08, h * 0.12, w * 0.84, h * 0.78),
                    img_bytes,
                    FitMode::Contain,
                );
                slide.add_element(SlideElement::Image(img));
                deck.slides.push(slide);
                extracted_images += 1;
            }
        } else {
            // Attach embedded images cleanly to slides
            for (idx, img_bytes) in decoded_data_images.into_iter().enumerate() {
                if idx < deck.slides.len() {
                    let img_bounds = Rect::new(w * 0.56, h * 0.24, w * 0.36, h * 0.64);
                    // Shrink existing body textbox on that slide if it would overlap
                    for elem in &mut deck.slides[idx].elements {
                        if let SlideElement::TextBox(tb) = elem {
                            if tb.bounds.y > h * 0.20 && tb.bounds.w > w * 0.50 {
                                tb.bounds.w = w * 0.44;
                            }
                        }
                    }
                    let img = ImageElement::new(img_bounds, img_bytes, FitMode::Contain);
                    deck.slides[idx].add_element(SlideElement::Image(img));
                    extracted_images += 1;
                } else {
                    let slide_num = deck.slides.len() + 1;
                    let mut slide = Slide::new(slide_num as u64, SlideLayout::Blank);
                    slide.title = format!("Slide {}", slide_num);
                    let img = ImageElement::new(
                        Rect::new(w * 0.08, h * 0.12, w * 0.84, h * 0.78),
                        img_bytes,
                        FitMode::Contain,
                    );
                    slide.add_element(SlideElement::Image(img));
                    deck.slides.push(slide);
                    extracted_images += 1;
                }
            }
        }
    }

    // 6. Preview image fallback
    let mut used_preview_fallback = false;
    if deck.slides.is_empty() {
        let preview_candidates = [
            "preview.jpg",
            "preview.png",
            "preview-web.jpg",
            "preview-web.png",
            "QuickLook/Preview.jpg",
            "QuickLook/Preview.png",
            "QuickLook/Thumbnail.jpg",
            "QuickLook/Thumbnail.png",
            "preview-micro.jpg",
        ];
        for cand in preview_candidates {
            if let Some(prev_bytes) = archive.extract_owned(cand, &mut total_extracted) {
                if sex_image::decode(&prev_bytes, &sex_image::Limits::PHOTO).is_ok() {
                    let mut slide = Slide::new(1, SlideLayout::Blank);
                    slide.title = if deck.metadata.title.is_empty() {
                        String::from("Imported Preview")
                    } else {
                        deck.metadata.title.clone()
                    };
                    let img = ImageElement::new(
                        Rect::new(w * 0.04, h * 0.06, w * 0.92, h * 0.88),
                        prev_bytes,
                        FitMode::Contain,
                    );
                    slide.add_element(SlideElement::Image(img));
                    deck.slides.push(slide);
                    extracted_images += 1;
                    used_preview_fallback = true;
                    break;
                }
            }
        }
    }

    // 7. Guaranteed fallback slide if metadata was present in an otherwise binary-only .key
    if deck.slides.is_empty() {
        let title = if deck.metadata.title.is_empty() {
            String::from("Imported Presentation")
        } else {
            deck.metadata.title.clone()
        };
        let mut slide = build_slide_from_texts(1, &[title], w, h, true);
        if !deck.metadata.description.is_empty() {
            slide.set_speaker_notes(deck.metadata.description.clone());
        }
        deck.slides.push(slide);
    }

    // Populate deck metadata title from slide 0 if missing
    if deck.metadata.title.is_empty() {
        if let Some(first) = deck.slides.first() {
            if !first.title.is_empty() {
                deck.metadata.title = first.title.clone();
            }
        }
    }

    let stats = KeynoteImportStats {
        slide_count: deck.slides.len(),
        text_slides,
        extracted_images,
        used_preview_fallback,
    };
    Ok((deck, stats))
}

#[inline]
fn starts_with_ignore_ascii_case(haystack: &str, prefix: &str) -> bool {
    let hb = haystack.as_bytes();
    let pb = prefix.as_bytes();
    hb.len() >= pb.len() && hb[..pb.len()].eq_ignore_ascii_case(pb)
}

#[inline]
fn ends_with_ignore_ascii_case(haystack: &str, suffix: &str) -> bool {
    let hb = haystack.as_bytes();
    let sb = suffix.as_bytes();
    hb.len() >= sb.len() && hb[hb.len() - sb.len()..].eq_ignore_ascii_case(sb)
}

#[inline]
fn contains_ignore_ascii_case(haystack: &str, needle: &str) -> bool {
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    if nb.is_empty() {
        return true;
    }
    if hb.len() < nb.len() {
        return false;
    }
    let first_lo = nb[0].to_ascii_lowercase();
    let first_hi = nb[0].to_ascii_uppercase();
    let end = hb.len() - nb.len();
    for i in 0..=end {
        let b = hb[i];
        if (b == first_lo || b == first_hi) && hb[i..i + nb.len()].eq_ignore_ascii_case(nb) {
            return true;
        }
    }
    false
}

fn looks_like_keynote_bundle(archive: &ArchiveReader<'_>) -> bool {
    let mut has_iwa = false;
    let mut has_apxl = false;
    let mut has_keynote_meta = false;
    let mut has_preview = false;
    let mut has_data_dir = false;
    let mut has_pptx_or_odp = false;

    for idx in 0..archive.entry_count() {
        let p = archive.entry_path(idx);
        if p.eq_ignore_ascii_case("ppt/presentation.xml") || p.eq_ignore_ascii_case("content.xml") {
            has_pptx_or_odp = true;
        }
        if (p.starts_with("Index/") || p.starts_with("index/")) && p.ends_with(".iwa") {
            has_iwa = true;
        }
        if p.eq_ignore_ascii_case("index.apxl") || p.eq_ignore_ascii_case("index.apxl.gz") {
            has_apxl = true;
        }
        if p.eq_ignore_ascii_case("Metadata/Properties.plist")
            || p.eq_ignore_ascii_case("Metadata/BuildVersionHistory.plist")
            || p.eq_ignore_ascii_case("Metadata/DocumentIdentifier")
        {
            has_keynote_meta = true;
        }
        if p.eq_ignore_ascii_case("preview.jpg")
            || p.eq_ignore_ascii_case("preview-web.jpg")
            || p.eq_ignore_ascii_case("QuickLook/Thumbnail.jpg")
            || p.eq_ignore_ascii_case("QuickLook/Preview.jpg")
        {
            has_preview = true;
        }
        if p.starts_with("Data/") || p.starts_with("data/") {
            has_data_dir = true;
        }
    }

    if has_iwa || has_apxl || has_keynote_meta {
        return true;
    }
    if has_preview && has_data_dir && !has_pptx_or_odp {
        return true;
    }
    false
}

#[inline]
fn is_slide_iwa_path(path: &str) -> bool {
    if !starts_with_ignore_ascii_case(path, "index/") || !ends_with_ignore_ascii_case(path, ".iwa")
    {
        return false;
    }
    let file = &path["index/".len()..];
    starts_with_ignore_ascii_case(file, "slide")
        && !contains_ignore_ascii_case(file, "master")
        && !contains_ignore_ascii_case(file, "theme")
}

#[inline]
fn is_keynote_data_image(path: &str) -> bool {
    if !starts_with_ignore_ascii_case(path, "data/") {
        return false;
    }
    ends_with_ignore_ascii_case(path, ".png")
        || ends_with_ignore_ascii_case(path, ".jpg")
        || ends_with_ignore_ascii_case(path, ".jpeg")
        || ends_with_ignore_ascii_case(path, ".webp")
        || ends_with_ignore_ascii_case(path, ".gif")
}

fn parse_properties_plist(xml: &str, deck: &mut Deck) {
    let mut scanner = XmlScanner::new(xml);
    // Support nested <dict> elements with a small stack of (dict_depth, pending_key).
    let mut dict_stack: Vec<(usize, Option<String>)> = Vec::new();
    let mut in_key = false;
    let mut in_string = false;
    let mut text_buf = String::new();

    while let Ok(Some(ev)) = scanner.next_event() {
        match ev {
            XmlEvent::Start {
                name, depth, empty, ..
            } => {
                if name == "dict" {
                    if let Some(&mut (dd, ref mut pending_key)) = dict_stack.last_mut() {
                        if depth == dd + 1 {
                            let _ = pending_key.take();
                        }
                    }
                    if !empty {
                        dict_stack.push((depth, None));
                    }
                } else if let Some(&mut (dd, ref mut pending_key)) = dict_stack.last_mut() {
                    if depth == dd + 1 {
                        if name == "key" {
                            if empty {
                                *pending_key = Some(String::new());
                            } else {
                                in_key = true;
                                text_buf.clear();
                            }
                        } else if name == "string" {
                            if empty {
                                let _ = pending_key.take();
                            } else {
                                in_string = true;
                                text_buf.clear();
                            }
                        } else {
                            // Any other value type consumes the pending key (matches baseline).
                            let _ = pending_key.take();
                        }
                    }
                }
            }
            XmlEvent::Text {
                raw,
                depth,
                is_cdata,
            } => {
                if let Some(&(dd, _)) = dict_stack.last() {
                    if depth == dd + 1 && (in_key || in_string) {
                        if is_cdata {
                            text_buf.push_str(raw);
                        } else {
                            push_decoded_entities(&mut text_buf, raw);
                        }
                    }
                }
            }
            XmlEvent::End { depth } => {
                if let Some(&(dd, _)) = dict_stack.last() {
                    if depth == dd {
                        dict_stack.pop();
                        in_key = false;
                        in_string = false;
                    } else if depth == dd + 1 {
                        if in_key {
                            in_key = false;
                            if let Some((_, ref mut pending_key)) = dict_stack.last_mut() {
                                *pending_key = Some(text_buf.trim().to_string());
                            }
                        } else if in_string {
                            in_string = false;
                            if let Some((_, ref mut pending_key)) = dict_stack.last_mut() {
                                if let Some(key) = pending_key.take() {
                                    let val = text_buf.trim();
                                    if !val.is_empty() {
                                        if key.eq_ignore_ascii_case("title")
                                            || key.eq_ignore_ascii_case("ksfwpdocumenttitle")
                                            || key.eq_ignore_ascii_case("kmditemtitle")
                                        {
                                            if deck.metadata.title.is_empty() {
                                                deck.metadata.title = val.to_string();
                                            }
                                        } else if key.eq_ignore_ascii_case("author")
                                            || key.eq_ignore_ascii_case("creator")
                                            || key.eq_ignore_ascii_case("kmditemauthors")
                                        {
                                            if deck.metadata.author.is_empty() {
                                                deck.metadata.author = val.to_string();
                                            }
                                        } else if key.eq_ignore_ascii_case("comment")
                                            || key.eq_ignore_ascii_case("description")
                                            || key.eq_ignore_ascii_case("kmditemdescription")
                                        {
                                            if deck.metadata.description.is_empty() {
                                                deck.metadata.description = val.to_string();
                                            }
                                        } else if key.eq_ignore_ascii_case("date")
                                            || key.eq_ignore_ascii_case("creationdate")
                                        {
                                            if deck.metadata.date.is_empty() {
                                                deck.metadata.date = val.to_string();
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn parse_apxl_into_deck(
    apxl_str: &str,
    archive: &mut ArchiveReader<'_>,
    total_extracted: &mut usize,
    deck: &mut Deck,
) -> bool {
    struct ApxlSlide {
        fallback_title: Option<String>,
        texts: Vec<String>,
        notes_acc: String,
        image_hrefs: Vec<String>,
    }

    let mut scanner = XmlScanner::new(apxl_str);
    let mut slides: Vec<ApxlSlide> = Vec::new();

    let mut cur_slide_depth: Option<usize> = None;
    let mut cur_slide: Option<ApxlSlide> = None;
    let mut notes_depth: Option<usize> = None;
    let mut notes_direct_buf = String::new();
    let mut p_depth: Option<usize> = None;
    let mut p_buf = String::new();
    let mut p_in_notes = false;

    loop {
        match scanner.next_event() {
            Ok(Some(ev)) => match ev {
                XmlEvent::Start {
                    name,
                    attrs_raw,
                    depth,
                    empty,
                } => {
                    let local = xml_local_name(name);
                    if cur_slide_depth.is_none() {
                        if local == "slide" && slides.len() < MAX_SLIDES {
                            let fallback_title = xml_attr(attrs_raw, "title")
                                .or_else(|| xml_attr(attrs_raw, "name"))
                                .map(|s| s.trim().to_string())
                                .filter(|s| !s.is_empty());
                            let s = ApxlSlide {
                                fallback_title,
                                texts: Vec::new(),
                                notes_acc: String::new(),
                                image_hrefs: Vec::new(),
                            };
                            if empty {
                                slides.push(s);
                            } else {
                                cur_slide_depth = Some(depth);
                                cur_slide = Some(s);
                                notes_depth = None;
                                p_depth = None;
                            }
                        }
                    } else {
                        if notes_depth.is_none()
                            && (local == "notes" || local == "speaker-notes")
                            && !empty
                        {
                            notes_depth = Some(depth);
                            notes_direct_buf.clear();
                        } else if p_depth.is_none() && local == "p" && !empty {
                            p_depth = Some(depth);
                            p_in_notes = notes_depth.is_some();
                            p_buf.clear();
                        } else if local == "image" {
                            if let Some(href) = xml_attr(attrs_raw, "href")
                                .or_else(|| xml_attr(attrs_raw, "src"))
                                .or_else(|| xml_attr(attrs_raw, "path"))
                            {
                                if let Some(ref mut s) = cur_slide {
                                    s.image_hrefs.push(href.into_owned());
                                }
                            }
                        }
                    }
                }
                XmlEvent::Text {
                    raw,
                    depth,
                    is_cdata,
                } => {
                    if p_depth == Some(depth) {
                        if is_cdata {
                            p_buf.push_str(raw);
                        } else {
                            push_decoded_entities(&mut p_buf, raw);
                        }
                    } else if notes_depth == Some(depth) {
                        if is_cdata {
                            notes_direct_buf.push_str(raw);
                        } else {
                            push_decoded_entities(&mut notes_direct_buf, raw);
                        }
                    }
                }
                XmlEvent::End { depth } => {
                    if p_depth == Some(depth) {
                        p_depth = None;
                        let trimmed = p_buf.trim();
                        if !trimmed.is_empty() {
                            if let Some(ref mut s) = cur_slide {
                                s.texts.push(trimmed.to_string());
                                if p_in_notes {
                                    if !s.notes_acc.is_empty() {
                                        s.notes_acc.push('\n');
                                    }
                                    s.notes_acc.push_str(trimmed);
                                }
                            }
                        }
                        p_in_notes = false;
                    } else if notes_depth == Some(depth) {
                        notes_depth = None;
                        let direct = notes_direct_buf.trim();
                        if !direct.is_empty() {
                            if let Some(ref mut s) = cur_slide {
                                // Match baseline ordering: direct notes text precedes child <p> notes.
                                if s.notes_acc.is_empty() {
                                    s.notes_acc.push_str(direct);
                                } else {
                                    let mut combined =
                                        String::with_capacity(direct.len() + 1 + s.notes_acc.len());
                                    combined.push_str(direct);
                                    combined.push('\n');
                                    combined.push_str(&s.notes_acc);
                                    s.notes_acc = combined;
                                }
                            }
                        }
                    } else if cur_slide_depth == Some(depth) {
                        cur_slide_depth = None;
                        if let Some(s) = cur_slide.take() {
                            slides.push(s);
                        }
                    }
                }
            },
            Ok(None) => break,
            Err(()) => return false,
        }
    }

    if slides.is_empty() {
        return false;
    }

    let w = deck.width();
    let h = deck.height();

    for (idx, mut sdata) in slides.into_iter().enumerate() {
        if sdata.texts.is_empty() {
            if let Some(t) = sdata.fallback_title {
                sdata.texts.push(t);
            }
        }
        let mut slide = build_slide_from_texts((idx + 1) as u64, &sdata.texts, w, h, idx == 0);
        if !sdata.notes_acc.is_empty() {
            slide.set_speaker_notes(sdata.notes_acc);
        }
        for href in sdata.image_hrefs {
            let clean = href.trim_start_matches("./");
            if let Some(data) = archive.extract_owned(clean, total_extracted) {
                let elem = ImageElement::new(
                    Rect::new(w * 0.56, h * 0.24, w * 0.36, h * 0.62),
                    data,
                    FitMode::Contain,
                );
                slide.add_element(SlideElement::Image(elem));
            }
        }
        deck.slides.push(slide);
    }

    !deck.slides.is_empty()
}

fn build_slide_from_texts(
    slide_id: u64,
    texts: &[String],
    width: f32,
    height: f32,
    is_first: bool,
) -> Slide {
    let layout = if is_first && texts.len() <= 2 {
        SlideLayout::TitleSlide
    } else {
        SlideLayout::TitleAndBody
    };
    let mut slide = Slide::new(slide_id, layout);

    let margin_x = width * 0.08;
    let margin_y = height * 0.08;
    let content_w = width - margin_x * 2.0;

    if let Some(title) = texts.first() {
        slide.title = title.clone();
        let mut title_tb = TextBox::new(Rect::new(margin_x, margin_y, content_w, height * 0.16));
        let mut p = Paragraph::new();
        p.push_run(TextRun::plain(title.clone(), 48.0).bold());
        title_tb.paragraphs.push(p);
        slide.add_element(SlideElement::TextBox(title_tb));
    }

    if texts.len() > 1 {
        let body_y = margin_y + height * 0.20;
        let body_h = height - body_y - margin_y;
        let mut body_tb = TextBox::new(Rect::new(margin_x, body_y, content_w, body_h));
        for line in &texts[1..] {
            if let Some(bullet) = line
                .strip_prefix("- ")
                .or_else(|| line.strip_prefix("• "))
            {
                body_tb.paragraphs.push(Paragraph::bullet(bullet, 26.0, 1));
            } else {
                body_tb
                    .paragraphs
                    .push(Paragraph::from_text(line.clone(), 26.0));
            }
        }
        slide.add_element(SlideElement::TextBox(body_tb));
    }

    slide
}

/// Decompress gzip payload (used for `index.apxl.gz`).
fn decompress_gzip(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 18 || data[0] != 0x1F || data[1] != 0x8B || data[2] != 8 {
        return None;
    }
    let flags = data[3];
    let mut pos = 10usize;
    if (flags & 0x04) != 0 {
        if pos + 2 > data.len() {
            return None;
        }
        let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos = pos.checked_add(2 + xlen)?;
    }
    if (flags & 0x08) != 0 {
        while pos < data.len() && data[pos] != 0 {
            pos += 1;
        }
        if pos >= data.len() {
            return None;
        }
        pos += 1;
    }
    if (flags & 0x10) != 0 {
        while pos < data.len() && data[pos] != 0 {
            pos += 1;
        }
        if pos >= data.len() {
            return None;
        }
        pos += 1;
    }
    if (flags & 0x02) != 0 {
        pos = pos.checked_add(2)?;
    }
    if pos + 8 > data.len() {
        return None;
    }
    let deflate_slice = &data[pos..data.len() - 8];
    miniz_oxide::inflate::decompress_to_vec_with_limit(deflate_slice, MAX_ARCHIVE_MEMBER_BYTES).ok()
}

/// Decompress Apple IWA Snappy-framed chunks directly into `out`, returning whether
/// `out` holds the decompressed stream (`false` means `raw` should be scanned directly).
fn decompress_iwa_payload_into(raw: &[u8], out: &mut Vec<u8>) -> bool {
    out.clear();
    if raw.len() >= 4 && raw[0] == 0x00 {
        let mut pos = 0usize;
        let mut decoded_any = false;
        while pos + 4 <= raw.len() {
            if raw[pos] != 0x00 {
                break;
            }
            let chunk_len = (raw[pos + 1] as usize)
                | ((raw[pos + 2] as usize) << 8)
                | ((raw[pos + 3] as usize) << 16);
            pos += 4;
            if chunk_len == 0
                || pos
                    .checked_add(chunk_len)
                    .map_or(true, |end| end > raw.len())
            {
                decoded_any = false;
                break;
            }
            let chunk = &raw[pos..pos + chunk_len];
            let Some((chunk_uncomp, _)) = read_varint(chunk, 0) else {
                decoded_any = false;
                break;
            };
            let Ok(chunk_uncomp_usize) = usize::try_from(chunk_uncomp) else {
                decoded_any = false;
                break;
            };
            if chunk_uncomp_usize > MAX_ARCHIVE_MEMBER_BYTES {
                decoded_any = false;
                break;
            }
            if out.len().saturating_add(chunk_uncomp_usize) > MAX_ARCHIVE_MEMBER_BYTES {
                break;
            }
            let saved_len = out.len();
            if decompress_snappy_into(chunk, out).is_some() {
                decoded_any = true;
                pos += chunk_len;
            } else {
                out.truncate(saved_len);
                decoded_any = false;
                break;
            }
        }
        if decoded_any && !out.is_empty() {
            return true;
        }
    }
    false
}

/// Decompress Apple IWA Snappy-framed chunks (`[0x00, len_lo, len_mid, len_hi] + raw_snappy`)
/// directly into a single output buffer without intermediate per-chunk allocations.
/// Falls back to returning `raw` if not framed (e.g. uncompressed protobuf stream).
pub(crate) fn decompress_iwa_payload(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len().saturating_mul(2).min(256 * 1024));
    if decompress_iwa_payload_into(raw, &mut out) {
        out
    } else {
        raw.to_vec()
    }
}

/// Pure-Rust `#![no_std]` Snappy raw block decompressor (bounded to `MAX_ARCHIVE_MEMBER_BYTES`).
#[allow(dead_code)]
pub(crate) fn decompress_snappy(input: &[u8]) -> Option<Vec<u8>> {
    let (uncomp_len, _) = read_varint(input, 0)?;
    let target_len = usize::try_from(uncomp_len).ok()?;
    if target_len > MAX_ARCHIVE_MEMBER_BYTES {
        return None;
    }
    let mut out = Vec::with_capacity(target_len.min(64 * 1024));
    decompress_snappy_into(input, &mut out)?;
    Some(out)
}

/// Decode a single raw Snappy block directly onto the end of `out`.
fn decompress_snappy_into(input: &[u8], out: &mut Vec<u8>) -> Option<()> {
    let (uncomp_len, mut pos) = read_varint(input, 0)?;
    let target_len = usize::try_from(uncomp_len).ok()?;
    if target_len > MAX_ARCHIVE_MEMBER_BYTES {
        return None;
    }

    let base = out.len();
    let end_limit = base.checked_add(target_len)?;
    out.reserve(target_len.min(64 * 1024));

    while pos < input.len() {
        let tag = input[pos];
        pos += 1;
        match tag & 0x03 {
            0x00 => {
                // Literal
                let lit_code = (tag >> 2) as usize;
                let lit_len = if lit_code < 60 {
                    lit_code + 1
                } else {
                    let extra_bytes = lit_code - 59; // 1..=4
                    if pos + extra_bytes > input.len() {
                        return None;
                    }
                    let mut n = 0usize;
                    for i in 0..extra_bytes {
                        n |= (input[pos + i] as usize) << (8 * i);
                    }
                    pos += extra_bytes;
                    n.checked_add(1)?
                };
                if pos.checked_add(lit_len)? > input.len() {
                    return None;
                }
                if out.len().saturating_add(lit_len) > end_limit {
                    return None;
                }
                out.extend_from_slice(&input[pos..pos + lit_len]);
                pos += lit_len;
            }
            0x01 => {
                // Copy with 1-byte offset
                let len = ((tag >> 2) & 0x07) as usize + 4;
                if pos >= input.len() {
                    return None;
                }
                let offset = (((tag >> 5) as usize) << 8) | (input[pos] as usize);
                pos += 1;
                copy_snappy_backref(out, base, offset, len, end_limit)?;
            }
            0x02 => {
                // Copy with 2-byte offset
                let len = (tag >> 2) as usize + 1;
                if pos + 2 > input.len() {
                    return None;
                }
                let offset = u16::from_le_bytes([input[pos], input[pos + 1]]) as usize;
                pos += 2;
                copy_snappy_backref(out, base, offset, len, end_limit)?;
            }
            _ => {
                // 0x03: Copy with 4-byte offset
                let len = (tag >> 2) as usize + 1;
                if pos + 4 > input.len() {
                    return None;
                }
                let offset = u32::from_le_bytes([
                    input[pos],
                    input[pos + 1],
                    input[pos + 2],
                    input[pos + 3],
                ]) as usize;
                pos += 4;
                copy_snappy_backref(out, base, offset, len, end_limit)?;
            }
        }
    }

    if out.len() != end_limit {
        return None;
    }
    Some(())
}

#[inline]
fn copy_snappy_backref(
    out: &mut Vec<u8>,
    block_base: usize,
    offset: usize,
    len: usize,
    end_limit: usize,
) -> Option<()> {
    let produced = out.len() - block_base;
    if offset == 0 || offset > produced || out.len().saturating_add(len) > end_limit {
        return None;
    }
    let start = out.len() - offset;
    if offset == 1 {
        let b = out[start];
        out.resize(out.len() + len, b);
    } else if offset >= len {
        out.extend_from_within(start..start + len);
    } else {
        // Overlapping repeat: double copied run via extend_from_within (O(log len) memcpys).
        let mut remaining = len;
        while remaining > 0 {
            let avail = out.len() - start;
            let step = remaining.min(avail);
            out.extend_from_within(start..start + step);
            remaining -= step;
        }
    }
    Some(())
}

#[inline]
fn read_varint(buf: &[u8], pos: usize) -> Option<(u64, usize)> {
    let b0 = *buf.get(pos)?;
    if b0 < 0x80 {
        return Some((b0 as u64, pos + 1));
    }
    let mut val = (b0 & 0x7F) as u64;
    let mut shift = 7u32;
    let mut p = pos + 1;
    while shift < 64 {
        let b = *buf.get(p)?;
        p += 1;
        if shift == 63 && b > 1 {
            return None;
        }
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Some((val, p));
        }
        shift += 7;
    }
    None
}

/// Extract clean user-facing text strings from an `.iwa` file.
pub(crate) fn extract_iwa_strings(raw_iwa: &[u8]) -> Vec<String> {
    let mut iwa_buf = Vec::new();
    let mut out = Vec::new();
    extract_iwa_strings_into(raw_iwa, &mut iwa_buf, &mut out);
    out
}

fn extract_iwa_strings_into(raw_iwa: &[u8], iwa_buf: &mut Vec<u8>, out: &mut Vec<String>) {
    let stream: &[u8] = if decompress_iwa_payload_into(raw_iwa, iwa_buf) {
        iwa_buf.as_slice()
    } else {
        raw_iwa
    };
    extract_iwa_strings_from_stream_into(stream, out);
}

fn extract_iwa_strings_from_stream(stream: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    extract_iwa_strings_from_stream_into(stream, &mut out);
    out
}

fn extract_iwa_strings_from_stream_into(stream: &[u8], out: &mut Vec<String>) {
    for msg in iter_iwa_messages(stream) {
        scan_proto_strings(msg, 0, out);
        if out.len() >= MAX_TEXT_FRAGMENTS_PER_UNIT {
            break;
        }
    }
    if out.is_empty() {
        scan_proto_strings(stream, 0, out);
    }
    out.dedup();
}

/// Group `Index/Document.iwa` into per-slide text vectors where possible.
fn extract_iwa_slide_groups(raw_iwa: &[u8]) -> Vec<Vec<String>> {
    let stream = decompress_iwa_payload(raw_iwa);
    let msgs = iter_iwa_messages(&stream);
    if msgs.len() > 1 {
        let mut groups = Vec::new();
        for msg in msgs {
            let mut texts = Vec::new();
            scan_proto_strings(msg, 0, &mut texts);
            texts.dedup();
            if !texts.is_empty() {
                groups.push(texts);
            }
        }
        if !groups.is_empty() {
            return groups;
        }
    }
    let flat = extract_iwa_strings_from_stream(&stream);
    if flat.is_empty() {
        Vec::new()
    } else {
        vec![flat]
    }
}

/// Parse IWA `ArchiveInfo` framing (`varint header_len` + `ArchiveInfo` + message payloads).
fn iter_iwa_messages<'a>(stream: &'a [u8]) -> Vec<&'a [u8]> {
    let mut messages = Vec::new();
    let mut lengths = Vec::new();
    let mut pos = 0usize;

    while pos < stream.len() && messages.len() < MAX_SLIDES * 8 {
        let Some((info_len_u64, after_len)) = read_varint(stream, pos) else {
            break;
        };
        let Ok(info_len) = usize::try_from(info_len_u64) else {
            break;
        };
        if info_len == 0 || after_len.saturating_add(info_len) > stream.len() {
            break;
        }
        let info_slice = &stream[after_len..after_len + info_len];
        lengths.clear();
        if !parse_archive_info_lengths(info_slice, &mut lengths) || lengths.is_empty() {
            break;
        }
        let mut cursor = after_len + info_len;
        let mut ok = true;
        for &plen in &lengths {
            if cursor.saturating_add(plen) > stream.len() {
                ok = false;
                break;
            }
            messages.push(&stream[cursor..cursor + plen]);
            cursor += plen;
        }
        if !ok || cursor <= pos {
            break;
        }
        pos = cursor;
    }

    if pos != stream.len() && messages.is_empty() {
        messages.push(stream);
    }
    messages
}

/// Extract `MessageInfo.length` fields from `TSP.ArchiveInfo` protobuf into `lengths`.
fn parse_archive_info_lengths(info: &[u8], lengths: &mut Vec<usize>) -> bool {
    let mut pos = 0usize;
    while pos < info.len() {
        let Some((tag, next)) = read_varint(info, pos) else {
            return false;
        };
        pos = next;
        let field_num = tag >> 3;
        let wire_type = tag & 0x07;
        match wire_type {
            0 => {
                let Some((_, n)) = read_varint(info, pos) else {
                    return false;
                };
                pos = n;
            }
            1 => {
                if pos + 8 > info.len() {
                    return false;
                }
                pos += 8;
            }
            2 => {
                let Some((len_u64, n)) = read_varint(info, pos) else {
                    return false;
                };
                let Ok(len) = usize::try_from(len_u64) else {
                    return false;
                };
                pos = n;
                if pos.saturating_add(len) > info.len() {
                    return false;
                }
                if field_num == 2 {
                    if let Some(msg_len) = parse_message_info_length(&info[pos..pos + len]) {
                        lengths.push(msg_len);
                    }
                }
                pos += len;
            }
            5 => {
                if pos + 4 > info.len() {
                    return false;
                }
                pos += 4;
            }
            _ => return false,
        }
    }
    true
}

fn parse_message_info_length(msg_info: &[u8]) -> Option<usize> {
    let mut pos = 0usize;
    let mut msg_len = None;
    while pos < msg_info.len() {
        let (tag, next) = read_varint(msg_info, pos)?;
        pos = next;
        let field_num = tag >> 3;
        let wire_type = tag & 0x07;
        match wire_type {
            0 => {
                let (val, n) = read_varint(msg_info, pos)?;
                pos = n;
                if field_num == 3 {
                    msg_len = usize::try_from(val).ok();
                }
            }
            1 => {
                if pos + 8 > msg_info.len() {
                    return None;
                }
                pos += 8;
            }
            2 => {
                let (len_u64, n) = read_varint(msg_info, pos)?;
                let len = usize::try_from(len_u64).ok()?;
                pos = n.checked_add(len)?;
                if pos > msg_info.len() {
                    return None;
                }
            }
            5 => {
                if pos + 4 > msg_info.len() {
                    return None;
                }
                pos += 4;
            }
            _ => return None,
        }
    }
    msg_len
}

fn scan_proto_strings(buf: &[u8], depth: usize, out: &mut Vec<String>) {
    if depth > MAX_PROTO_DEPTH || out.len() >= MAX_TEXT_FRAGMENTS_PER_UNIT {
        return;
    }
    let mut pos = 0usize;
    while pos < buf.len() && out.len() < MAX_TEXT_FRAGMENTS_PER_UNIT {
        let Some((tag, next)) = read_varint(buf, pos) else {
            break;
        };
        let field_num = tag >> 3;
        let wire_type = tag & 0x07;
        if field_num == 0 {
            break;
        }
        pos = next;
        match wire_type {
            0 => {
                let Some((_, n)) = read_varint(buf, pos) else {
                    break;
                };
                pos = n;
            }
            1 => {
                if pos + 8 > buf.len() {
                    break;
                }
                pos += 8;
            }
            2 => {
                let Some((len_u64, n)) = read_varint(buf, pos) else {
                    break;
                };
                let Ok(len) = usize::try_from(len_u64) else {
                    break;
                };
                pos = n;
                if pos.saturating_add(len) > buf.len() {
                    break;
                }
                let slice = &buf[pos..pos + len];
                pos += len;

                // Single-pass classification: check ASCII printable first so plain text
                // skips protobuf wire validation and skips redundant UTF-8 checks, while
                // binary payloads with hard control bytes skip `from_utf8` entirely.
                match classify_slice(slice) {
                    SliceClass::PrintableAscii => {
                        if let Ok(s) = core::str::from_utf8(slice) {
                            push_meaningful_lines(s.trim(), true, out);
                        }
                    }
                    SliceClass::PrintableUtf8(s) => {
                        push_meaningful_lines(s.trim(), true, out);
                    }
                    SliceClass::BinaryHardControl => {
                        if slice.len() >= 2 && is_valid_proto_wire(slice) {
                            scan_proto_strings(slice, depth + 1, out);
                        }
                    }
                    SliceClass::BinaryOrControl => {
                        if slice.len() >= 2 && is_valid_proto_wire(slice) {
                            scan_proto_strings(slice, depth + 1, out);
                        } else if let Ok(s) = core::str::from_utf8(slice) {
                            push_meaningful_lines(s.trim(), false, out);
                        }
                    }
                }
            }
            5 => {
                if pos + 4 > buf.len() {
                    break;
                }
                pos += 4;
            }
            _ => break,
        }
    }
}

enum SliceClass<'a> {
    PrintableAscii,
    PrintableUtf8(&'a str),
    /// Contains a non-whitespace control byte (`0x00..=0x08`, `0x0E..=0x1F`, `0x7F`) so it
    /// can never pass `is_meaningful_slide_text` even after `.trim()`.
    BinaryHardControl,
    BinaryOrControl,
}

#[inline]
fn classify_slice(slice: &[u8]) -> SliceClass<'_> {
    if slice.is_empty() {
        return SliceClass::BinaryHardControl;
    }
    let mut non_ascii = false;
    for &b in slice {
        if b < 0x20 {
            if b == b'\n' || b == b'\r' || b == b'\t' {
                continue;
            }
            // VT (0x0B) and FF (0x0C) are Unicode whitespace and could be stripped by `.trim()`.
            if b == 0x0B || b == 0x0C {
                return SliceClass::BinaryOrControl;
            }
            return SliceClass::BinaryHardControl;
        } else if b == 0x7F {
            return SliceClass::BinaryHardControl;
        } else if b >= 0x80 {
            non_ascii = true;
        }
    }
    if !non_ascii {
        return SliceClass::PrintableAscii;
    }
    match core::str::from_utf8(slice) {
        Ok(s)
            if !s
                .chars()
                .any(|c| c.is_control() && c != '\n' && c != '\r' && c != '\t') =>
        {
            SliceClass::PrintableUtf8(s)
        }
        _ => SliceClass::BinaryOrControl,
    }
}

#[inline]
fn push_meaningful_lines(clean: &str, already_no_ctrl: bool, out: &mut Vec<String>) {
    if !is_meaningful_slide_text_fast(clean, already_no_ctrl) {
        return;
    }
    if !clean.as_bytes().contains(&b'\n') {
        out.push(String::from(clean));
        return;
    }
    for line in clean.lines() {
        let l = line.trim();
        if is_meaningful_slide_text_fast(l, already_no_ctrl) {
            out.push(String::from(l));
        }
    }
}

fn is_valid_proto_wire(slice: &[u8]) -> bool {
    let mut pos = 0usize;
    let mut fields = 0usize;
    while pos < slice.len() {
        let Some((tag, next)) = read_varint(slice, pos) else {
            return false;
        };
        let field_num = tag >> 3;
        let wire_type = tag & 0x07;
        if field_num == 0 || field_num > 10_000 {
            return false;
        }
        pos = next;
        match wire_type {
            0 => {
                let Some((_, n)) = read_varint(slice, pos) else {
                    return false;
                };
                pos = n;
            }
            1 => {
                if pos + 8 > slice.len() {
                    return false;
                }
                pos += 8;
            }
            2 => {
                let Some((len_u64, n)) = read_varint(slice, pos) else {
                    return false;
                };
                let Ok(len) = usize::try_from(len_u64) else {
                    return false;
                };
                pos = n;
                if pos.saturating_add(len) > slice.len() {
                    return false;
                }
                pos += len;
            }
            5 => {
                if pos + 4 > slice.len() {
                    return false;
                }
                pos += 4;
            }
            _ => return false,
        }
        fields += 1;
    }
    pos == slice.len() && fields > 0
}

#[inline]
fn has_blocked_prefix(s: &str) -> bool {
    match s.as_bytes()[0] {
        b'T' => {
            s.starts_with("TSP.")
                || s.starts_with("TSWP.")
                || s.starts_with("TSS.")
                || s.starts_with("TSD.")
                || s.starts_with("TSCH.")
                || s.starts_with("TSCE.")
                || s.starts_with("TSK.")
                || s.starts_with("TimesNewRoman")
        }
        b'K' => s.starts_with("KN."),
        b'c' => s.starts_with("com.apple."),
        b'H' => s.starts_with("Helvetica"),
        b'S' => s.starts_with("SFPro"),
        b'P' => s.starts_with("PingFang"),
        b'C' => s.starts_with("CourierNew"),
        b'A' => s.starts_with("Arial") || s.starts_with("AppleColorEmoji"),
        b'L' => s.starts_with("LucidaGrande"),
        _ => false,
    }
}

#[inline]
fn is_meaningful_slide_text_fast(s: &str, already_no_ctrl: bool) -> bool {
    if s.is_empty() || s.len() > 8192 {
        return false;
    }
    if !already_no_ctrl
        && s.chars()
            .any(|c| c.is_control() && c != '\n' && c != '\r' && c != '\t')
    {
        return false;
    }
    if !s.bytes().any(|b| b.is_ascii_alphanumeric()) && !s.chars().any(|c| c.is_alphanumeric()) {
        return false;
    }
    if has_blocked_prefix(s) {
        return false;
    }
    if s.len() == 36 && is_uuid_like(s) {
        return false;
    }
    true
}

#[inline]
fn is_uuid_like(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 36 {
        return false;
    }
    b[8] == b'-'
        && b[13] == b'-'
        && b[18] == b'-'
        && b[23] == b'-'
        && b.iter().all(|&c| c == b'-' || c.is_ascii_hexdigit())
}

#[inline]
fn parse_u64_ascii_digits(bytes: &[u8]) -> u64 {
    let mut val = 0u64;
    for &b in bytes {
        let d = (b - b'0') as u64;
        let Some(next) = val.checked_mul(10).and_then(|v| v.checked_add(d)) else {
            return 0;
        };
        val = next;
    }
    val
}

fn natural_cmp(a: &str, b: &str) -> core::cmp::Ordering {
    let mut ia = a.as_bytes();
    let mut ib = b.as_bytes();
    while !ia.is_empty() && !ib.is_empty() {
        if ia[0].is_ascii_digit() && ib[0].is_ascii_digit() {
            let mut na_len = 1;
            while na_len < ia.len() && ia[na_len].is_ascii_digit() {
                na_len += 1;
            }
            let mut nb_len = 1;
            while nb_len < ib.len() && ib[nb_len].is_ascii_digit() {
                nb_len += 1;
            }
            let va = parse_u64_ascii_digits(&ia[..na_len]);
            let vb = parse_u64_ascii_digits(&ib[..nb_len]);
            match va.cmp(&vb) {
                core::cmp::Ordering::Equal => {
                    ia = &ia[na_len..];
                    ib = &ib[nb_len..];
                }
                ord => return ord,
            }
        } else {
            match ia[0].cmp(&ib[0]) {
                core::cmp::Ordering::Equal => {
                    ia = &ia[1..];
                    ib = &ib[1..];
                }
                ord => return ord,
            }
        }
    }
    ia.len().cmp(&ib.len())
}
