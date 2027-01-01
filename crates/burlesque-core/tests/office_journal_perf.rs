// SPDX-License-Identifier: GPL-3.0-only
//! Parity, edge-case, adversarial, and paired `--release` wall-clock microbenchmarks
//! for `burlesque-core` Office importers/exporters (`pptx`, `keynote`) and `cow_journal`.

use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::sync::Arc;
use std::time::{Duration, Instant};

use burlesque_core::animation::{BuildEffect, BuildStep, BuildTrigger};
use burlesque_core::chart::{ChartElement, ChartKind, ChartSeries};
use burlesque_core::cow_journal::{
    decode_deck_header, decode_slide, encode_deck_header, encode_slide, CoWSlideJournal,
    DeckHeader, JournalCommitRecord, JournalError, SlideDeltaOp, WAL_COMMIT_SENTINEL,
    WAL_FRAME_MAGIC, WAL_MAGIC, WAL_VERSION,
};
use burlesque_core::deck::{AspectRatio, Deck, Slide};
use burlesque_core::elements::{
    Background, CodeBlock, FitMode, ImageElement, Paragraph, Shape, ShapeKind, SlideElement,
    StrokeStyle, TableCell, TableElement, TextAlign, TextBox, TextRun, Transition,
};
use burlesque_core::hash::{Blake3Hasher, ContentDigest, Fnv1a64Hasher};
use burlesque_core::keynote::{import_keynote, import_keynote_with_stats, KeynoteImportStats};
use burlesque_core::layout::SlideLayout;
use burlesque_core::morph::ElementMeta;
use burlesque_core::pptx::{
    export_pptx, extract_archive_file, import_pptx, parse_hex_color, MAX_ARCHIVE_ENTRIES,
    MAX_ARCHIVE_MEMBER_BYTES, MAX_SLIDES,
};
use burlesque_core::theme::Theme;
use burlesque_core::xml_utils::XmlNode;
use burlesque_core::{Error, Result};
use sex_canvas::{Color, Rect};
use sex_image::Image;

/// Build a valid 2x2 RGB PNG image accepted by `sex_image::decode`.
fn make_valid_png() -> Vec<u8> {
    let mut png = vec![0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
    let ihdr_data = [0, 0, 0, 2, 0, 0, 0, 2, 8, 2, 0, 0, 0];
    let mut ihdr = Vec::with_capacity(4 + ihdr_data.len());
    ihdr.extend_from_slice(b"IHDR");
    ihdr.extend_from_slice(&ihdr_data);
    png.extend_from_slice(&(ihdr_data.len() as u32).to_be_bytes());
    png.extend_from_slice(&ihdr);
    png.extend_from_slice(&crc32fast::hash(&ihdr).to_be_bytes());

    let raw_scanlines = [
        0x00, 0xFF, 0x00, 0x00, 0xFF, 0x00, 0x00, 0x00, 0xFF, 0x00, 0x00, 0xFF, 0x00, 0x00,
    ];
    let comp = miniz_oxide::deflate::compress_to_vec_zlib(&raw_scanlines, 6);
    let mut idat = Vec::with_capacity(4 + comp.len());
    idat.extend_from_slice(b"IDAT");
    idat.extend_from_slice(&comp);
    png.extend_from_slice(&(comp.len() as u32).to_be_bytes());
    png.extend_from_slice(&idat);
    png.extend_from_slice(&crc32fast::hash(&idat).to_be_bytes());

    let iend = b"IEND";
    png.extend_from_slice(&0u32.to_be_bytes());
    png.extend_from_slice(iend);
    png.extend_from_slice(&crc32fast::hash(iend).to_be_bytes());
    png
}

// ============================================================================
// Embedded verbatim `origin/master` baseline implementations for exact parity
// and paired wall-clock microbenchmarking.
// ============================================================================

mod baseline {
    use super::*;

    fn px_per_pt(emu_h: f32, deck_h: f32) -> f32 {
        if emu_h.is_finite() && emu_h > 0.0 && deck_h.is_finite() && deck_h > 0.0 {
            deck_h / (emu_h / 12_700.0)
        } else {
            deck_h / 540.0
        }
    }

    fn emu_to_pixels(emu: f32, emu_total: f32, logical_total: f32) -> f32 {
        if !emu.is_finite() {
            return 0.0;
        }
        let res = if emu_total.is_finite()
            && emu_total > 0.0
            && logical_total.is_finite()
            && logical_total > 0.0
        {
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

    fn resolve_relative_path(base_file: &str, relative: &str) -> String {
        let mut parts: Vec<&str> = base_file.split('/').collect();
        parts.pop();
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

    fn placeholder_key(sp: &XmlNode) -> Option<(String, Option<String>)> {
        let ph = sp.child("nvSpPr")?.child("nvPr")?.child("ph")?;
        Some((
            String::from(ph.attr("type").unwrap_or("body")),
            ph.attr("idx").map(String::from),
        ))
    }

    fn same_ph_type(a: &str, b: &str) -> bool {
        fn norm(t: &str) -> &str {
            match t {
                "ctrTitle" => "title",
                "subTitle" | "obj" => "body",
                o => o,
            }
        }
        norm(a) == norm(b)
    }

    fn xfrm_emu(sp: &XmlNode) -> Option<[f32; 4]> {
        let xfrm = sp.child("spPr")?.child("xfrm")?;
        let g = |tag: &str, a: &str| {
            xfrm.child(tag)
                .and_then(|o| o.attr(a))
                .and_then(|v| v.parse::<f32>().ok())
        };
        Some([
            g("off", "x")?,
            g("off", "y")?,
            g("ext", "cx")?,
            g("ext", "cy")?,
        ])
    }

    fn placeholder_frames(
        archive: &sex_archive::Archive<&[u8]>,
        layout: &str,
        total: &mut usize,
    ) -> Vec<(String, Option<String>, [f32; 4])> {
        let mut out: Vec<(String, Option<String>, [f32; 4])> = Vec::new();
        let mut part = String::from(layout);
        for _ in 0..2 {
            let Some(bytes) = extract_archive_file(archive, &part, total) else {
                break;
            };
            let Some(xml) = core::str::from_utf8(&bytes)
                .ok()
                .and_then(|x| XmlNode::parse(x).ok())
            else {
                break;
            };
            let mut sps = Vec::new();
            xml.find_all("sp", &mut sps);
            for sp in sps {
                let (Some((t, idx)), Some(r)) = (placeholder_key(sp), xfrm_emu(sp)) else {
                    continue;
                };
                if !out.iter().any(|(ot, oi, _)| {
                    (idx.is_some() && *oi == idx) || (oi.is_none() && idx.is_none() && *ot == t)
                }) {
                    out.push((t, idx, r));
                }
            }
            let rels = {
                let mut parts: Vec<&str> = part.split('/').collect();
                let file = parts.pop().unwrap_or("");
                format!("{}/_rels/{}.rels", parts.join("/"), file)
            };
            let Some(rb) = extract_archive_file(archive, &rels, total) else {
                break;
            };
            let Some(rx) = core::str::from_utf8(&rb)
                .ok()
                .and_then(|x| XmlNode::parse(x).ok())
            else {
                break;
            };
            let Some(master) = rx
                .children_named("Relationship")
                .find(|r| r.attr("Type").is_some_and(|t| t.ends_with("/slideMaster")))
                .and_then(|r| r.attr("Target"))
            else {
                break;
            };
            part = resolve_relative_path(&part, master);
        }
        out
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

    fn image_ext(data: &[u8]) -> &'static str {
        if data.starts_with(b"\x89PNG") {
            "png"
        } else if data.starts_with(&[0xFF, 0xD8]) {
            "jpeg"
        } else if data.starts_with(b"GIF8") {
            "gif"
        } else if data.starts_with(b"BM") {
            "bmp"
        } else {
            "bin"
        }
    }

    fn master_parts() -> Vec<(&'static str, String)> {
        const NS: &str = "xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\"";
        const HEAD: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n";
        const TREE: &str = "<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/></p:spTree></p:cSld>";
        const CLR: &str = "<p:clrMap bg1=\"lt1\" tx1=\"dk1\" bg2=\"lt2\" tx2=\"dk2\" accent1=\"accent1\" accent2=\"accent2\" accent3=\"accent3\" accent4=\"accent4\" accent5=\"accent5\" accent6=\"accent6\" hlink=\"hlink\" folHlink=\"folHlink\"/>";
        const REL: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
        let rels = |body: &str| {
            format!("{HEAD}<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">{body}</Relationships>")
        };
        vec![
            ("ppt/slideMasters/slideMaster1.xml", format!("{HEAD}<p:sldMaster {NS}>{TREE}{CLR}<p:sldLayoutIdLst><p:sldLayoutId id=\"2147483649\" r:id=\"rId1\"/></p:sldLayoutIdLst></p:sldMaster>")),
            ("ppt/slideMasters/_rels/slideMaster1.xml.rels", rels(&format!("<Relationship Id=\"rId1\" Type=\"{REL}/slideLayout\" Target=\"../slideLayouts/slideLayout1.xml\"/><Relationship Id=\"rId2\" Type=\"{REL}/theme\" Target=\"../theme/theme1.xml\"/>"))),
            ("ppt/slideLayouts/slideLayout1.xml", format!("{HEAD}<p:sldLayout {NS} type=\"blank\" preserve=\"1\">{TREE}<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>")),
            ("ppt/slideLayouts/_rels/slideLayout1.xml.rels", rels(&format!("<Relationship Id=\"rId1\" Type=\"{REL}/slideMaster\" Target=\"../slideMasters/slideMaster1.xml\"/>"))),
            ("ppt/notesMasters/notesMaster1.xml", format!("{HEAD}<p:notesMaster {NS}>{TREE}{CLR}</p:notesMaster>")),
            ("ppt/notesMasters/_rels/notesMaster1.xml.rels", rels(&format!("<Relationship Id=\"rId1\" Type=\"{REL}/theme\" Target=\"../theme/theme1.xml\"/>"))),
        ]
    }

    /// Verbatim `origin/master` `export_pptx` using `sex_archive::ArchiveBuilder` and `format!`.
    pub fn export_pptx(deck: &Deck) -> Result<Vec<u8>> {
        let mut builder = sex_archive::ArchiveBuilder::new(sex_archive::OutputFormat::Zip);
        let (emu_w, emu_h) = deck.slide_emu.unwrap_or(match deck.aspect_ratio {
            AspectRatio::Ratio16x9 => (12192000, 6858000),
            AspectRatio::Ratio16x10 => (12192000, 7620000),
            AspectRatio::Ratio4x3 => (9144000, 6858000),
            AspectRatio::Custom { width, height } => {
                ((width * 9525.0) as u64, (height * 9525.0) as u64)
            }
        });
        let (fx, fy) = (
            emu_w as f32 / deck.width().max(1.0),
            emu_h as f32 / deck.height().max(1.0),
        );
        let sz_of = |px: f32| {
            libm::roundf((px / px_per_pt(emu_h as f32, deck.height())) * 100.0)
                .clamp(100.0, 400_000.0) as u32
        };
        let frame = |b: &Rect| {
            (
                libm::roundf(b.x * fx) as i64,
                libm::roundf(b.y * fy) as i64,
                libm::roundf(b.w * fx).max(0.0) as i64,
                libm::roundf(b.h * fy).max(0.0) as i64,
            )
        };

        let mut media: Vec<(usize, usize, String, &[u8])> = Vec::new();
        for (si, slide) in deck.slides.iter().enumerate() {
            for (ei, el) in slide.elements.iter().enumerate() {
                if let SlideElement::Image(img) = el {
                    if img.data.is_empty() {
                        continue;
                    }
                    let ext = image_ext(&img.data);
                    media.push((si, ei, format!("image{}.{}", media.len() + 1, ext), &img.data));
                }
            }
        }

        let mut charts: Vec<(usize, usize, usize)> = Vec::new();
        for (si, slide) in deck.slides.iter().enumerate() {
            for (ei, el) in slide.elements.iter().enumerate() {
                if let SlideElement::Chart(_) = el {
                    charts.push((si, ei, charts.len() + 1));
                }
            }
        }

        let mut ct_defaults = String::new();
        let mut ct = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">\n<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>\n<Default Extension=\"xml\" ContentType=\"application/xml\"/>\n<Override PartName=\"/ppt/presentation.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml\"/>\n<Override PartName=\"/ppt/theme/theme1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.theme+xml\"/>\n<Override PartName=\"/ppt/slideMasters/slideMaster1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml\"/>\n<Override PartName=\"/ppt/slideLayouts/slideLayout1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml\"/>\n<Override PartName=\"/ppt/notesMasters/notesMaster1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml\"/>\n");
        for ext in ["png", "jpeg", "gif", "bmp", "bin"] {
            if media.iter().any(|m| m.2.ends_with(ext)) {
                let ctype = if ext == "bin" {
                    String::from("application/octet-stream")
                } else {
                    format!("image/{ext}")
                };
                ct_defaults.push_str(&format!(
                    "<Default Extension=\"{ext}\" ContentType=\"{ctype}\"/>\n"
                ));
            }
        }
        for i in 1..=deck.slide_count() {
            ct.push_str(&format!("<Override PartName=\"/ppt/slides/slide{i}.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.slide+xml\"/>\n"));
            ct.push_str(&format!("<Override PartName=\"/ppt/notesSlides/notesSlide{i}.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml\"/>\n"));
        }
        for (_, _, n) in &charts {
            ct.push_str(&format!("<Override PartName=\"/ppt/charts/chart{n}.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.drawingml.chart+xml\"/>\n"));
        }
        ct.push_str(&ct_defaults);
        ct.push_str("</Types>");
        let ct_bytes = ct.into_bytes();
        builder
            .add_file(
                "[Content_Types].xml",
                ct_bytes.len() as u64,
                0,
                sex_archive::VecReader::new(ct_bytes),
            )
            .map_err(|_| Error::Io)?;

        let root_rels = b"<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"ppt/presentation.xml\"/>\n</Relationships>";
        builder
            .add_file("_rels/.rels", root_rels.len() as u64, 0, &root_rels[..])
            .map_err(|_| Error::Io)?;

        let mut pres = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<p:presentation xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\n<p:sldMasterIdLst><p:sldMasterId id=\"2147483648\" r:id=\"rIdM\"/></p:sldMasterIdLst>\n<p:notesMasterIdLst><p:notesMasterId r:id=\"rIdN\"/></p:notesMasterIdLst>\n<p:sldIdLst>\n");
        for i in 1..=deck.slide_count() {
            pres.push_str(&format!("<p:sldId id=\"{}\" r:id=\"rId{i}\"/>\n", 255 + i));
        }
        pres.push_str(&format!("</p:sldIdLst>\n<p:sldSz cx=\"{emu_w}\" cy=\"{emu_h}\"/>\n<p:notesSz cx=\"{emu_h}\" cy=\"{emu_w}\"/>\n</p:presentation>"));
        let pres_bytes = pres.into_bytes();
        builder
            .add_file(
                "ppt/presentation.xml",
                pres_bytes.len() as u64,
                0,
                sex_archive::VecReader::new(pres_bytes),
            )
            .map_err(|_| Error::Io)?;

        let mut pres_rels = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n");
        for i in 1..=deck.slide_count() {
            pres_rels.push_str(&format!("<Relationship Id=\"rId{i}\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide\" Target=\"slides/slide{i}.xml\"/>\n"));
        }
        pres_rels.push_str(&format!(
            "<Relationship Id=\"rId{}\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme\" Target=\"theme/theme1.xml\"/>\n<Relationship Id=\"rIdM\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster\" Target=\"slideMasters/slideMaster1.xml\"/>\n<Relationship Id=\"rIdN\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster\" Target=\"notesMasters/notesMaster1.xml\"/>\n</Relationships>",
            deck.slide_count() + 1
        ));
        for (path, xml) in master_parts() {
            let b = xml.into_bytes();
            builder
                .add_file(path, b.len() as u64, 0, sex_archive::VecReader::new(b))
                .map_err(|_| Error::Io)?;
        }
        let pr_bytes = pres_rels.into_bytes();
        builder
            .add_file(
                "ppt/_rels/presentation.xml.rels",
                pr_bytes.len() as u64,
                0,
                sex_archive::VecReader::new(pr_bytes),
            )
            .map_err(|_| Error::Io)?;

        let pal = &deck.theme.palette;
        let theme_xml = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<a:theme xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" name=\"{}\">\n<a:themeElements><a:clrScheme name=\"Burlesque\">\n<a:dk1><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:dk1>\n<a:lt1><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:lt1>\n<a:accent1><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:accent1>\n<a:accent2><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:accent2>\n</a:clrScheme></a:themeElements></a:theme>",
            deck.theme.name,
            pal.foreground.r(), pal.foreground.g(), pal.foreground.b(),
            pal.background.r(), pal.background.g(), pal.background.b(),
            pal.primary_accent.r(), pal.primary_accent.g(), pal.primary_accent.b(),
            pal.secondary_accent.r(), pal.secondary_accent.g(), pal.secondary_accent.b(),
        );
        let tb = theme_xml.into_bytes();
        builder
            .add_file(
                "ppt/theme/theme1.xml",
                tb.len() as u64,
                0,
                sex_archive::VecReader::new(tb),
            )
            .map_err(|_| Error::Io)?;

        for (i, slide) in deck.slides.iter().enumerate() {
            let slide_num = i + 1;
            let trans_tag = match slide.transition {
                Transition::Dissolve => "<p:transition><p:dissolve/></p:transition>\n",
                Transition::PushLeft => "<p:transition><p:push dir=\"l\"/></p:transition>\n",
                Transition::PushRight => "<p:transition><p:push dir=\"r\"/></p:transition>\n",
                Transition::WipeRight => "<p:transition><p:wipe dir=\"r\"/></p:transition>\n",
                Transition::ZoomIn => "<p:transition><p:zoom/></p:transition>\n",
                Transition::Fade => "<p:transition><p:fade/></p:transition>\n",
                _ => "",
            };
            let mut slide_xml = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<p:sld xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\n<p:cSld><p:spTree>\n<p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>\n<p:grpSpPr><a:xfrm><a:off x=\"0\" y=\"0\"/><a:ext cx=\"0\" cy=\"0\"/></a:xfrm></p:grpSpPr>\n");
            let mut sp_id = 2;
            let title_in_elements = slide.elements.iter().any(|el| {
                if let SlideElement::TextBox(tb) = el {
                    tb.plain_text().contains(&slide.title)
                } else {
                    false
                }
            });
            if !slide.title.is_empty() && !title_in_elements {
                let (off_x, off_y, ext_x, ext_y) =
                    frame(&Rect::new(80.0, 60.0, deck.width() - 160.0, 120.0));
                slide_xml.push_str(&format!(
                    "<p:sp><p:nvSpPr><p:cNvPr id=\"{sp_id}\" name=\"Title {sp_id}\"/><p:cNvSpPr><a:spLocks noGrp=\"1\"/></p:cNvSpPr><p:nvPr><p:ph type=\"title\"/></p:nvPr></p:nvSpPr>\n<p:spPr><a:xfrm><a:off x=\"{off_x}\" y=\"{off_y}\"/><a:ext cx=\"{ext_x}\" cy=\"{ext_y}\"/></a:xfrm></p:spPr>\n<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:pPr algn=\"ctr\"/><a:r><a:rPr sz=\"4400\" b=\"1\"><a:solidFill><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:solidFill></a:rPr><a:t>{}</a:t></a:r></a:p></p:txBody></p:sp>\n",
                    pal.foreground.r(), pal.foreground.g(), pal.foreground.b(),
                    escape_xml(&slide.title)
                ));
                sp_id += 1;
            }
            for (ei, elem) in slide.elements.iter().enumerate() {
                match elem {
                    SlideElement::Image(img) => {
                        let Some(k) = media.iter().position(|m| m.0 == i && m.1 == ei) else {
                            continue;
                        };
                        let (off_x, off_y, ext_x, ext_y) = frame(&img.bounds);
                        slide_xml.push_str(&format!(
                            "<p:pic><p:nvPicPr><p:cNvPr id=\"{sp_id}\" name=\"Picture {sp_id}\"/><p:cNvPicPr><a:picLocks noChangeAspect=\"1\"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>\n<p:blipFill><a:blip r:embed=\"rIdImg{}\"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>\n<p:spPr><a:xfrm><a:off x=\"{off_x}\" y=\"{off_y}\"/><a:ext cx=\"{ext_x}\" cy=\"{ext_y}\"/></a:xfrm><a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom></p:spPr></p:pic>\n",
                            k + 1
                        ));
                        sp_id += 1;
                    }
                    SlideElement::Chart(ch) => {
                        let Some(k) = charts.iter().find(|c| c.0 == i && c.1 == ei).map(|c| c.2)
                        else {
                            continue;
                        };
                        let (off_x, off_y, ext_x, ext_y) = frame(&ch.bounds);
                        slide_xml.push_str(&format!(
                            "<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id=\"{sp_id}\" name=\"Chart {sp_id}\"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>\n<p:xfrm><a:off x=\"{off_x}\" y=\"{off_y}\"/><a:ext cx=\"{ext_x}\" cy=\"{ext_y}\"/></p:xfrm>\n<a:graphic><a:graphicData uri=\"http://schemas.openxmlformats.org/drawingml/2006/chart\"><c:chart xmlns:c=\"http://schemas.openxmlformats.org/drawingml/2006/chart\" r:id=\"rIdCh{k}\"/></a:graphicData></a:graphic></p:graphicFrame>\n"
                        ));
                        sp_id += 1;
                    }
                    SlideElement::TextBox(tb) => {
                        let (off_x, off_y, ext_x, ext_y) = frame(&tb.bounds);
                        slide_xml.push_str(&format!(
                            "<p:sp><p:nvSpPr><p:cNvPr id=\"{sp_id}\" name=\"TextBox {sp_id}\"/><p:cNvSpPr txBox=\"1\"/><p:nvPr/></p:nvSpPr>\n<p:spPr><a:xfrm><a:off x=\"{off_x}\" y=\"{off_y}\"/><a:ext cx=\"{ext_x}\" cy=\"{ext_y}\"/></a:xfrm></p:spPr>\n<p:txBody><a:bodyPr/><a:lstStyle/>\n"
                        ));
                        sp_id += 1;
                        for p in &tb.paragraphs {
                            let lvl_attr = if p.bullet_level > 0 {
                                format!(" lvl=\"{}\"", p.bullet_level.saturating_sub(1))
                            } else {
                                String::new()
                            };
                            let algn = match p.alignment {
                                TextAlign::Center => " algn=\"ctr\"",
                                TextAlign::Right => " algn=\"r\"",
                                TextAlign::Justify => " algn=\"just\"",
                                _ => "",
                            };
                            slide_xml.push_str(&format!("<a:p><a:pPr{lvl_attr}{algn}/>"));
                            for r in &p.runs {
                                let bold_attr = if r.bold { " b=\"1\"" } else { "" };
                                let italic_attr = if r.italic { " i=\"1\"" } else { "" };
                                let sz_attr = format!(" sz=\"{}\"", sz_of(r.font_size));
                                let clr_tag = if let Some(c) = r.color {
                                    format!(
                                        "<a:solidFill><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:solidFill>",
                                        c.r(), c.g(), c.b()
                                    )
                                } else {
                                    String::new()
                                };
                                let escaped = escape_xml(&r.text);
                                slide_xml.push_str(&format!(
                                    "<a:r><a:rPr{sz_attr}{bold_attr}{italic_attr}>{clr_tag}</a:rPr><a:t>{escaped}</a:t></a:r>"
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
                            format!(
                                "<a:solidFill><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:solidFill>",
                                fill.r(), fill.g(), fill.b()
                            )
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
                                "<p:cxnSp><p:nvCxnSpPr><p:cNvPr id=\"{sp_id}\" name=\"Connector {sp_id}\"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>\n<p:spPr><a:xfrm><a:off x=\"{off_x}\" y=\"{off_y}\"/><a:ext cx=\"{ext_x}\" cy=\"{ext_y}\"/></a:xfrm><a:prstGeom prst=\"line\"><a:avLst/></a:prstGeom>{stroke_tag}</p:spPr>\n</p:cxnSp>\n"
                            ));
                        } else {
                            slide_xml.push_str(&format!(
                                "<p:sp><p:nvSpPr><p:cNvPr id=\"{sp_id}\" name=\"Shape {sp_id}\"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>\n<p:spPr><a:xfrm><a:off x=\"{off_x}\" y=\"{off_y}\"/><a:ext cx=\"{ext_x}\" cy=\"{ext_y}\"/></a:xfrm><a:prstGeom prst=\"{prst}\"><a:avLst/></a:prstGeom>{fill_tag}{stroke_tag}</p:spPr>\n</p:sp>\n"
                            ));
                        }
                        sp_id += 1;
                    }
                    SlideElement::Table(t) => {
                        let (off_x, off_y, ext_x, ext_y) = frame(&t.bounds);
                        slide_xml.push_str(&format!(
                            "<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id=\"{sp_id}\" name=\"Table {sp_id}\"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr>\n<p:xfrm><a:off x=\"{off_x}\" y=\"{off_y}\"/><a:ext cx=\"{ext_x}\" cy=\"{ext_y}\"/></p:xfrm>\n<a:graphic><a:graphicData uri=\"http://schemas.openxmlformats.org/drawingml/2006/table\">\n<a:tbl><a:tblPr/><a:tblGrid>"
                        ));
                        sp_id += 1;
                        let col_w = (ext_x / t.cols.max(1) as i64).max(1000);
                        for _ in 0..t.cols {
                            slide_xml.push_str(&format!("<a:gridCol w=\"{col_w}\"/>"));
                        }
                        slide_xml.push_str("</a:tblGrid>\n");
                        for row in &t.cells {
                            slide_xml.push_str("<a:tr h=\"370840\">");
                            for cell in row {
                                let esc = escape_xml(&cell.text);
                                let bold_attr = if cell.bold { " b=\"1\"" } else { "" };
                                slide_xml.push_str(&format!(
                                    "<a:tc><a:txBody><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr{bold_attr}><a:solidFill><a:srgbClr val=\"FFFFFF\"/></a:solidFill></a:rPr><a:t>{esc}</a:t></a:r></a:p></a:txBody></a:tc>"
                                ));
                            }
                            slide_xml.push_str("</a:tr>\n");
                        }
                        slide_xml
                            .push_str("</a:tbl></a:graphicData></a:graphic></p:graphicFrame>\n");
                    }
                    _ => {}
                }
            }
            slide_xml.push_str("</p:spTree></p:cSld>\n");
            slide_xml.push_str(trans_tag);
            slide_xml.push_str("</p:sld>");
            let sb = slide_xml.into_bytes();
            builder
                .add_file(
                    &format!("ppt/slides/slide{slide_num}.xml"),
                    sb.len() as u64,
                    0,
                    sex_archive::VecReader::new(sb),
                )
                .map_err(|_| Error::Io)?;

            let notes_rel = format!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide\" Target=\"../notesSlides/notesSlide{slide_num}.xml\"/>\n<Relationship Id=\"rIdL\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout\" Target=\"../slideLayouts/slideLayout1.xml\"/>\n{}</Relationships>",
                media.iter().enumerate().filter(|(_, m)| m.0 == i).map(|(k, m)| format!("<Relationship Id=\"rIdImg{}\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/image\" Target=\"../media/{}\"/>\n", k + 1, m.2)).collect::<String>()
                    + &charts.iter().filter(|c| c.0 == i).map(|c| format!("<Relationship Id=\"rIdCh{}\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart\" Target=\"../charts/chart{}.xml\"/>\n", c.2, c.2)).collect::<String>()
            );
            let nrb = notes_rel.into_bytes();
            builder
                .add_file(
                    &format!("ppt/slides/_rels/slide{slide_num}.xml.rels"),
                    nrb.len() as u64,
                    0,
                    sex_archive::VecReader::new(nrb),
                )
                .map_err(|_| Error::Io)?;

            let _note_text = escape_xml(slide.notes());
            let notes_slide_xml = format!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<p:notes xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\">\n<p:cSld><p:spTree>\n<p:nvGrpSpPr><p:cNvPr id=\"1\" name=\"\"/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>\n<p:sp><p:nvSpPr><p:cNvPr id=\"2\" name=\"Notes\"/><p:cNvSpPr><a:spLocks noGrp=\"1\"/></p:cNvSpPr><p:nvPr><p:ph type=\"body\" idx=\"1\"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>{}</p:txBody></p:sp>\n</p:spTree></p:cSld>\n</p:notes>",
                slide.notes().split('\n').map(|l| format!("<a:p><a:r><a:t>{}</a:t></a:r></a:p>", escape_xml(l))).collect::<String>()
            );
            let notes_rels = format!("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">\n<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster\" Target=\"../notesMasters/notesMaster1.xml\"/>\n<Relationship Id=\"rId2\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide\" Target=\"../slides/slide{slide_num}.xml\"/>\n</Relationships>");
            let nr2 = notes_rels.into_bytes();
            builder
                .add_file(
                    &format!("ppt/notesSlides/_rels/notesSlide{slide_num}.xml.rels"),
                    nr2.len() as u64,
                    0,
                    sex_archive::VecReader::new(nr2),
                )
                .map_err(|_| Error::Io)?;
            let nsb = notes_slide_xml.into_bytes();
            builder
                .add_file(
                    &format!("ppt/notesSlides/notesSlide{slide_num}.xml"),
                    nsb.len() as u64,
                    0,
                    sex_archive::VecReader::new(nsb),
                )
                .map_err(|_| Error::Io)?;
        }

        let accents = (
            deck.theme.palette.primary_accent,
            deck.theme.palette.secondary_accent,
        );
        for (si, ei, n) in &charts {
            let SlideElement::Chart(ch) = &deck.slides[*si].elements[*ei] else {
                continue;
            };
            let xml = burlesque_core::chart::chart_xml(&ch.data, accents);
            let xb = xml.into_bytes();
            builder
                .add_file(
                    &format!("ppt/charts/chart{n}.xml"),
                    xb.len() as u64,
                    0,
                    sex_archive::VecReader::new(xb),
                )
                .map_err(|_| Error::Io)?;
        }
        for m in &media {
            builder
                .add_file(
                    &format!("ppt/media/{}", m.2),
                    m.3.len() as u64,
                    0,
                    sex_archive::VecReader::new(m.3.to_vec()),
                )
                .map_err(|_| Error::Io)?;
        }
        let mut out = Vec::new();
        builder
            .write(&mut out, &mut sex_archive::no_progress)
            .map_err(|_| Error::Io)?;
        Ok(out)
    }

    /// Verbatim `origin/master` `import_pptx` using `sex_archive::Archive` + `XmlNode::parse`.
    pub fn import_pptx(bytes: &[u8]) -> Result<Deck> {
        let archive = sex_archive::Archive::open(bytes).map_err(|_| Error::InvalidFormat)?;
        if archive.entries().len() > MAX_ARCHIVE_ENTRIES {
            return Err(Error::MalformedDocument);
        }
        let mut total_extracted = 0usize;
        let pres_bytes =
            extract_archive_file(&archive, "ppt/presentation.xml", &mut total_extracted)
                .ok_or(Error::MalformedDocument)?;
        let pres_str = core::str::from_utf8(&pres_bytes).map_err(|_| Error::MalformedDocument)?;
        let pres_xml = XmlNode::parse(pres_str).map_err(|_| Error::MalformedDocument)?;

        let (slide_emu_w, slide_emu_h) = if let Some(sld_sz) = pres_xml.child("sldSz") {
            let cx = sld_sz
                .attr("cx")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(12192000.0);
            let cy = sld_sz
                .attr("cy")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(6858000.0);
            (cx, cy)
        } else {
            (12192000.0, 6858000.0)
        };
        let ratio = if slide_emu_h > 0.0 {
            slide_emu_w / slide_emu_h
        } else {
            16.0 / 9.0
        };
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

        if let Some(theme_bytes) =
            extract_archive_file(&archive, "ppt/theme/theme1.xml", &mut total_extracted)
        {
            if let Ok(theme_str) = core::str::from_utf8(&theme_bytes) {
                if let Ok(theme_xml) = XmlNode::parse(theme_str) {
                    let mut schemes = Vec::new();
                    theme_xml.find_all("clrScheme", &mut schemes);
                    if let Some(scheme) = schemes.first() {
                        let parse_node_clr = |node_name: &str| -> Option<Color> {
                            let node = scheme.child(node_name)?;
                            let srgb = node.child("srgbClr")?;
                            parse_hex_color(srgb.attr("val")?)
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

        let mut slide_rels = Vec::new();
        if let Some(rels_bytes) = extract_archive_file(
            &archive,
            "ppt/_rels/presentation.xml.rels",
            &mut total_extracted,
        ) {
            if let Ok(rels_str) = core::str::from_utf8(&rels_bytes) {
                if let Ok(rels_xml) = XmlNode::parse(rels_str) {
                    for rel in rels_xml.children_named("Relationship") {
                        let id = rel.attr("Id").unwrap_or("");
                        let target = rel.attr("Target").unwrap_or("");
                        let rel_type = rel.attr("Type").unwrap_or("");
                        let is_slide = if rel_type.is_empty() {
                            target.contains("slides/slide")
                        } else {
                            rel_type.ends_with("/slide")
                        };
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

        let mut ordered_slide_paths = Vec::new();
        if let Some(sld_id_lst) = pres_xml.child("sldIdLst") {
            for sld_id in sld_id_lst.children_named("sldId") {
                if let Some(rid) = sld_id
                    .attributes
                    .iter()
                    .find(|(k, _)| k == "r:id" || (k.ends_with(":id") && k.len() > 3))
                    .map(|(_, v)| v.as_str())
                {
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

        for (slide_idx, slide_path) in ordered_slide_paths.iter().enumerate() {
            let Some(slide_data) = extract_archive_file(&archive, slide_path, &mut total_extracted)
            else {
                continue;
            };
            let Ok(slide_xml_str) = core::str::from_utf8(&slide_data) else {
                continue;
            };
            let Ok(slide_xml) = XmlNode::parse(slide_xml_str) else {
                continue;
            };
            let mut slide = Slide::new((slide_idx + 1) as u64, SlideLayout::Blank);
            let slide_rels_path = {
                let mut parts: Vec<&str> = slide_path.split('/').collect();
                if let Some(file) = parts.pop() {
                    parts.push("_rels");
                    let rn = format!("{file}.rels");
                    parts.push(&rn);
                    parts.join("/")
                } else {
                    String::new()
                }
            };
            let mut img_rels = Vec::new();
            let mut chart_rels: Vec<(String, String)> = Vec::new();
            let mut notes_slide_path = None;
            let mut layout_path = None;
            if let Some(srd) =
                extract_archive_file(&archive, &slide_rels_path, &mut total_extracted)
            {
                if let Ok(srs) = core::str::from_utf8(&srd) {
                    if let Ok(srx) = XmlNode::parse(srs) {
                        for rel in srx.children_named("Relationship") {
                            let id = rel.attr("Id").unwrap_or("");
                            let target = rel.attr("Target").unwrap_or("");
                            let rel_type = rel.attr("Type").unwrap_or("");
                            if rel_type.ends_with("/chart") {
                                chart_rels.push((
                                    String::from(id),
                                    resolve_relative_path(slide_path, target),
                                ));
                            } else if rel_type.ends_with("/image") || target.contains("media/") {
                                img_rels.push((
                                    String::from(id),
                                    resolve_relative_path(slide_path, target),
                                ));
                            } else if rel_type.ends_with("/notesSlide")
                                || target.contains("notesSlide")
                            {
                                notes_slide_path = Some(resolve_relative_path(slide_path, target));
                            } else if rel_type.ends_with("/slideLayout") {
                                layout_path = Some(resolve_relative_path(slide_path, target));
                            }
                        }
                    }
                }
            }

            if let Some(notes_path) = notes_slide_path {
                if let Some(nd) = extract_archive_file(&archive, &notes_path, &mut total_extracted)
                {
                    if let Ok(ns) = core::str::from_utf8(&nd) {
                        if let Ok(nx) = XmlNode::parse(ns) {
                            let mut notes_text = String::new();
                            let mut paragraphs = Vec::new();
                            nx.find_all("p", &mut paragraphs);
                            for p in paragraphs {
                                let mut ts = Vec::new();
                                p.find_all("t", &mut ts);
                                let mut pt = String::new();
                                for t in ts {
                                    pt.push_str(&t.text);
                                }
                                let tr = pt.trim();
                                if !tr.is_empty() && tr != "<#>" {
                                    if !notes_text.is_empty() {
                                        notes_text.push('\n');
                                    }
                                    notes_text.push_str(tr);
                                }
                            }
                            slide.set_speaker_notes(notes_text);
                        }
                    }
                }
            }

            let mut trans_nodes = Vec::new();
            slide_xml.find_all("transition", &mut trans_nodes);
            if let Some(trans) = trans_nodes.first() {
                if trans.child("dissolve").is_some() {
                    slide.transition = Transition::Dissolve;
                } else if let Some(push) = trans.child("push") {
                    slide.transition = if push.attr("dir") == Some("r") {
                        Transition::PushRight
                    } else {
                        Transition::PushLeft
                    };
                } else if trans.child("wipe").is_some() {
                    slide.transition = Transition::WipeRight;
                } else if trans.child("zoom").is_some() {
                    slide.transition = Transition::ZoomIn;
                } else if trans.child("fade").is_some() {
                    slide.transition = Transition::Fade;
                }
            }

            let mut shape_nodes = Vec::new();
            slide_xml.find_all("sp", &mut shape_nodes);
            slide_xml.find_all("cxnSp", &mut shape_nodes);
            let inherited = layout_path
                .as_deref()
                .map(|l| placeholder_frames(&archive, l, &mut total_extracted))
                .unwrap_or_default();
            for sp in shape_nodes {
                let frame = placeholder_key(sp).and_then(|k| {
                    inherited
                        .iter()
                        .find(|(_, i, _)| k.1.is_some() && *i == k.1)
                        .or_else(|| inherited.iter().find(|(t, _, _)| same_ph_type(t, &k.0)))
                        .map(|f| f.2)
                });
                let accents = (
                    deck.theme.palette.primary_accent,
                    deck.theme.palette.secondary_accent,
                );
                let mut bounds = Rect::new(0.0, 0.0, 200.0, 100.0);
                if let (None, Some([x, y, cx, cy])) = (xfrm_emu(sp), frame) {
                    bounds = Rect::new(
                        emu_to_pixels(x, slide_emu_w, deck.width()),
                        emu_to_pixels(y, slide_emu_h, deck.height()),
                        emu_to_pixels(cx, slide_emu_w, deck.width()).max(0.0),
                        emu_to_pixels(cy, slide_emu_h, deck.height()).max(0.0),
                    );
                }
                if let Some(sp_pr) = sp.child("spPr") {
                    if let Some(xfrm) = sp_pr.child("xfrm") {
                        let x = xfrm.child("off").and_then(|o| o.attr("x")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
                        let y = xfrm.child("off").and_then(|o| o.attr("y")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
                        let cx = xfrm.child("ext").and_then(|e| e.attr("cx")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(1000.0);
                        let cy = xfrm.child("ext").and_then(|e| e.attr("cy")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(1000.0);
                        bounds = Rect::new(
                            emu_to_pixels(x, slide_emu_w, deck.width()),
                            emu_to_pixels(y, slide_emu_h, deck.height()),
                            emu_to_pixels(cx, slide_emu_w, deck.width()).max(0.0),
                            emu_to_pixels(cy, slide_emu_h, deck.height()).max(0.0),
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
                    if let Some(sf) = sp_pr.child("solidFill") {
                        if let Some(srgb) = sf.child("srgbClr") {
                            if let Some(v) = srgb.attr("val") {
                                fill_color = parse_hex_color(v);
                            }
                        }
                    }
                    if let Some(ln) = sp_pr.child("ln") {
                        let w_emu = ln.attr("w").and_then(|v| v.parse::<f32>().ok()).unwrap_or(12700.0);
                        let sw = emu_to_pixels(w_emu, slide_emu_w, deck.width()).max(1.0);
                        let mut sc = Color::BLACK;
                        if let Some(sf) = ln.child("solidFill") {
                            if let Some(srgb) = sf.child("srgbClr") {
                                if let Some(v) = srgb.attr("val") {
                                    if let Some(c) = parse_hex_color(v) {
                                        sc = c;
                                    }
                                }
                            }
                        }
                        stroke = Some(StrokeStyle { color: sc, width: sw });
                    }
                }
                let mut text_box = None;
                if let Some(tx_body) = sp.child("txBody") {
                    let mut paragraphs = Vec::new();
                    for p in tx_body.children_named("p") {
                        let mut para = Paragraph::new();
                        if let Some(p_pr) = p.child("pPr") {
                            if let Some(lvl) = p_pr.attr("lvl").and_then(|v| v.parse::<u8>().ok()) {
                                para.bullet_level = lvl.min(8).saturating_add(1);
                            }
                            if let Some(algn) = p_pr.attr("algn") {
                                para.alignment = match algn {
                                    "ctr" => TextAlign::Center,
                                    "r" => TextAlign::Right,
                                    "just" => TextAlign::Justify,
                                    _ => TextAlign::Left,
                                };
                            }
                        }
                        for r in p.children_named("r") {
                            let run_text = r.child("t").map(|t| t.text.clone()).unwrap_or_default();
                            if !run_text.is_empty() {
                                let mut font_sz = 24.0;
                                let mut bold = false;
                                let mut italic = false;
                                let mut text_color = None;
                                if let Some(r_pr) = r.child("rPr") {
                                    if let Some(sz) = r_pr.attr("sz").and_then(|v| v.parse::<f32>().ok()) {
                                        let computed = (sz / 100.0) * px_per_pt(slide_emu_h, deck.height());
                                        if computed.is_finite() && computed > 0.0 {
                                            font_sz = computed.clamp(4.0, 400.0);
                                        }
                                    }
                                    bold = r_pr.attr("b") == Some("1");
                                    italic = r_pr.attr("i") == Some("1");
                                    if let Some(sf) = r_pr.child("solidFill") {
                                        if let Some(srgb) = sf.child("srgbClr") {
                                            if let Some(v) = srgb.attr("val") {
                                                text_color = parse_hex_color(v);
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
                                para.push_run(run);
                            }
                        }
                        if !para.runs.is_empty() {
                            paragraphs.push(para);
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
                if sp.name == "cxnSp" || sp.name.ends_with(":cxnSp") {
                    shape_kind = Some(ShapeKind::Line);
                }
                if let Some(style) = sp.child("style") {
                    let scheme = |r: &XmlNode| -> Option<Color> {
                        if let Some(v) = r.child("srgbClr").and_then(|c| c.attr("val")) {
                            return parse_hex_color(v);
                        }
                        let sc = r.child("schemeClr")?;
                        let base = if sc.attr("val") == Some("accent2") { accents.1 } else { accents.0 };
                        match sc.child("shade").and_then(|s| s.attr("val")).and_then(|v| v.parse::<f32>().ok()) {
                            Some(k) => {
                                let k = (k / 100_000.0).clamp(0.0, 1.0);
                                Some(Color::rgb((base.r() as f32 * k) as u8, (base.g() as f32 * k) as u8, (base.b() as f32 * k) as u8))
                            }
                            None => Some(base),
                        }
                    };
                    let idx = |r: &XmlNode| r.attr("idx").and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
                    if fill_color.is_none() && sp.name != "cxnSp" && !sp.name.ends_with(":cxnSp") {
                        if let Some(r) = style.child("fillRef").filter(|r| idx(r) > 0) {
                            fill_color = scheme(r);
                        }
                    }
                    if stroke.is_none() {
                        if let Some(r) = style.child("lnRef").filter(|r| idx(r) > 0) {
                            let w = [9_525.0, 25_400.0, 38_100.0][(idx(r) as usize).clamp(1, 3) - 1];
                            stroke = scheme(r).map(|color| StrokeStyle {
                                color,
                                width: emu_to_pixels(w, slide_emu_w, deck.width()).max(1.0),
                            });
                        }
                    }
                }
                if shape_kind == Some(ShapeKind::Line) && stroke.is_none() {
                    stroke = Some(StrokeStyle { color: Color::BLACK, width: 1.0 });
                }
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
                if let Some(tb) = text_box {
                    slide.add_element(SlideElement::TextBox(tb));
                }
            }

            let mut gf_nodes = Vec::new();
            slide_xml.find_all("graphicFrame", &mut gf_nodes);
            for gf in gf_nodes {
                let mut charts = Vec::new();
                gf.find_all("chart", &mut charts);
                if let Some(id) = charts.iter().find_map(|c| c.attr("id")) {
                    if let Some((_, path)) = chart_rels.iter().find(|(i, _)| i == id) {
                        if let Some(bytes) = extract_archive_file(&archive, path, &mut total_extracted) {
                            if let Ok(xml) = core::str::from_utf8(&bytes) {
                                if let Some(data) = burlesque_core::chart::parse_chart_xml(xml) {
                                    let xfrm = gf.child("xfrm");
                                    let n = |a: Option<&XmlNode>, k: &str, d: f32| {
                                        a.and_then(|o| o.attr(k)).and_then(|v| v.parse::<f32>().ok()).unwrap_or(d)
                                    };
                                    let (off, ext) = (xfrm.and_then(|x| x.child("off")), xfrm.and_then(|x| x.child("ext")));
                                    let bounds = Rect::new(
                                        emu_to_pixels(n(off, "x", 0.0), slide_emu_w, deck.width()),
                                        emu_to_pixels(n(off, "y", 0.0), slide_emu_h, deck.height()),
                                        emu_to_pixels(n(ext, "cx", 1000.0), slide_emu_w, deck.width()).max(20.0),
                                        emu_to_pixels(n(ext, "cy", 1000.0), slide_emu_h, deck.height()).max(20.0),
                                    );
                                    let source = Some(burlesque_core::chart::ChartSource {
                                        xml: String::from(xml),
                                        workbook: None,
                                        data: data.clone(),
                                    });
                                    slide.add_element(SlideElement::Chart(ChartElement {
                                        bounds,
                                        data,
                                        magic_key: None,
                                        source,
                                    }));
                                    continue;
                                }
                            }
                        }
                    }
                }
                let mut bounds = Rect::new(100.0, 100.0, 600.0, 300.0);
                if let Some(xfrm) = gf.child("xfrm") {
                    let x = xfrm.child("off").and_then(|o| o.attr("x")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
                    let y = xfrm.child("off").and_then(|o| o.attr("y")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
                    let cx = xfrm.child("ext").and_then(|e| e.attr("cx")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(1000.0);
                    let cy = xfrm.child("ext").and_then(|e| e.attr("cy")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(1000.0);
                    bounds = Rect::new(
                        emu_to_pixels(x, slide_emu_w, deck.width()),
                        emu_to_pixels(y, slide_emu_h, deck.height()),
                        emu_to_pixels(cx, slide_emu_w, deck.width()).max(20.0),
                        emu_to_pixels(cy, slide_emu_h, deck.height()).max(20.0),
                    );
                }
                let mut tbl_nodes = Vec::new();
                gf.find_all("tbl", &mut tbl_nodes);
                if let Some(tbl) = tbl_nodes.first() {
                    let mut tr_nodes = Vec::new();
                    tbl.find_all("tr", &mut tr_nodes);
                    if !tr_nodes.is_empty() {
                        let rows_count = tr_nodes.len().min(50);
                        let cols_count = tr_nodes[0].children_named("tc").count().min(50).max(1);
                        let mut table = TableElement::new(bounds, rows_count, cols_count);
                        for (r, tr) in tr_nodes.iter().enumerate().take(rows_count) {
                            let mut tc_nodes = Vec::new();
                            tr.find_all("tc", &mut tc_nodes);
                            for (c, tc) in tc_nodes.iter().enumerate().take(cols_count) {
                                let mut ts = Vec::new();
                                tc.find_all("t", &mut ts);
                                let mut cell_text = String::new();
                                for t in ts {
                                    cell_text.push_str(&t.text);
                                }
                                let mut cell = TableCell::new(cell_text.trim());
                                cell.bold = r == 0;
                                table.set_cell(r, c, cell);
                            }
                        }
                        slide.add_element(SlideElement::Table(table));
                    }
                }
            }

            let mut pic_nodes = Vec::new();
            slide_xml.find_all("pic", &mut pic_nodes);
            for pic in pic_nodes {
                let mut bounds = Rect::new(0.0, 0.0, 300.0, 200.0);
                if let Some(sp_pr) = pic.child("spPr") {
                    if let Some(xfrm) = sp_pr.child("xfrm") {
                        let x = xfrm.child("off").and_then(|o| o.attr("x")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
                        let y = xfrm.child("off").and_then(|o| o.attr("y")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
                        let cx = xfrm.child("ext").and_then(|e| e.attr("cx")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(1000.0);
                        let cy = xfrm.child("ext").and_then(|e| e.attr("cy")).and_then(|v| v.parse::<f32>().ok()).unwrap_or(1000.0);
                        bounds = Rect::new(
                            emu_to_pixels(x, slide_emu_w, deck.width()),
                            emu_to_pixels(y, slide_emu_h, deck.height()),
                            emu_to_pixels(cx, slide_emu_w, deck.width()).max(0.0),
                            emu_to_pixels(cy, slide_emu_h, deck.height()).max(0.0),
                        );
                    }
                }
                if let Some(embed_id) = pic.child("blipFill").and_then(|b| b.child("blip")).and_then(|b| b.attr("embed")) {
                    if let Some((_, img_path)) = img_rels.iter().find(|(id, _)| id == embed_id) {
                        if let Some(data) = extract_archive_file(&archive, img_path, &mut total_extracted) {
                            slide.add_element(SlideElement::Image(ImageElement::new(bounds, data, FitMode::Contain)));
                        }
                    }
                }
            }

            deck.slides.push(slide);
        }
        if deck.slides.is_empty() {
            deck.add_slide(SlideLayout::TitleSlide);
        }
        Ok(deck)
    }

    // ---- Verbatim `origin/master` CoWSlideJournal core (commit, checkout, replay, compact) ----

    #[derive(Clone)]
    struct BaseMatState {
        header_digest: ContentDigest,
        slides: Vec<(u64, ContentDigest)>,
        state_hash: ContentDigest,
    }

    fn base_state_hash(header_digest: ContentDigest, slides: &[(u64, ContentDigest)]) -> ContentDigest {
        let mut b3 = Blake3Hasher::new();
        let mut fnv = Fnv1a64Hasher::new();
        let domain = b"burlesque.cow.state.v1";
        b3.update(domain);
        fnv.update(domain);
        let hb = header_digest.to_bytes();
        b3.update(&hb);
        fnv.update(&hb);
        let count = (slides.len() as u32).to_le_bytes();
        b3.update(&count);
        fnv.update(&count);
        for &(slide_id, digest) in slides {
            let idb = slide_id.to_le_bytes();
            let db = digest.to_bytes();
            b3.update(&idb);
            b3.update(&db);
            fnv.update(&idb);
            fnv.update(&db);
        }
        ContentDigest {
            blake3: b3.finalize(),
            fnv64: fnv.finalize(),
        }
    }

    pub struct BaselineJournal {
        header_blobs: BTreeMap<ContentDigest, (Arc<DeckHeader>, Vec<u8>)>,
        slide_blobs: BTreeMap<ContentDigest, (Arc<Slide>, Vec<u8>)>,
        commits: Vec<JournalCommitRecord>,
        head_state: BaseMatState,
    }

    impl BaselineJournal {
        pub fn new() -> Self {
            Self {
                header_blobs: BTreeMap::new(),
                slide_blobs: BTreeMap::new(),
                commits: Vec::new(),
                head_state: BaseMatState {
                    header_digest: ContentDigest::ZERO,
                    slides: Vec::new(),
                    state_hash: ContentDigest::ZERO,
                },
            }
        }

        pub fn hash_slide(slide: &Slide) -> ContentDigest {
            ContentDigest::hash_bytes(&encode_slide(slide))
        }

        pub fn hash_deck(deck: &Deck) -> ContentDigest {
            let header_digest = ContentDigest::hash_bytes(&encode_deck_header(&DeckHeader::from_deck(deck)));
            let slide_entries: Vec<(u64, ContentDigest)> = deck
                .slides
                .iter()
                .map(|s| (s.id, Self::hash_slide(s)))
                .collect();
            base_state_hash(header_digest, &slide_entries)
        }

        pub fn commit_deck(&mut self, deck: &Deck, timestamp_us: u64) -> ContentDigest {
            let header = DeckHeader::from_deck(deck);
            let header_bytes = encode_deck_header(&header);
            let header_digest = ContentDigest::hash_bytes(&header_bytes);

            let mut new_entries: Vec<(u64, ContentDigest, Vec<u8>, &Slide)> =
                Vec::with_capacity(deck.slides.len());
            for slide in &deck.slides {
                let encoded = encode_slide(slide);
                let digest = ContentDigest::hash_bytes(&encoded);
                new_entries.push((slide.id, digest, encoded, slide));
            }
            let new_order_pairs: Vec<(u64, ContentDigest)> =
                new_entries.iter().map(|(id, d, _, _)| (*id, *d)).collect();
            let new_state_hash = base_state_hash(header_digest, &new_order_pairs);
            if !self.commits.is_empty() && new_state_hash == self.head_state.state_hash {
                return new_state_hash;
            }
            let mut ops = Vec::new();
            let mut new_header_to_store = None;
            let mut new_slides_to_store = Vec::new();
            let mut staged = BTreeSet::new();

            if self.commits.is_empty() || header_digest != self.head_state.header_digest {
                let enc = if self.header_blobs.contains_key(&header_digest) {
                    None
                } else {
                    new_header_to_store = Some((header_digest, header, header_bytes.clone()));
                    Some(header_bytes)
                };
                ops.push(SlideDeltaOp::UpdateDeckHeader {
                    header_digest,
                    encoded_header: enc,
                });
            }

            let mut old_by_id: BTreeMap<u64, ContentDigest> = BTreeMap::new();
            for &(id, d) in &self.head_state.slides {
                old_by_id.insert(id, d);
            }
            let new_ids_set: BTreeSet<u64> = new_entries.iter().map(|(id, _, _, _)| *id).collect();
            let mut simulated_order: Vec<u64> = self.head_state.slides.iter().map(|(id, _)| *id).collect();
            for &(old_id, old_digest) in &self.head_state.slides {
                if !new_ids_set.contains(&old_id) {
                    ops.push(SlideDeltaOp::RemoveSlide { slide_id: old_id, old_digest });
                    simulated_order.retain(|&x| x != old_id);
                }
            }
            for (slide_id, new_digest, encoded, slide_ref) in new_entries {
                match old_by_id.get(&slide_id).copied() {
                    Some(old_digest) if old_digest == new_digest => {}
                    Some(old_digest) => {
                        let payload = if self.slide_blobs.contains_key(&new_digest) || staged.contains(&new_digest) {
                            None
                        } else {
                            staged.insert(new_digest);
                            new_slides_to_store.push((new_digest, slide_ref.clone(), encoded.clone()));
                            Some(encoded)
                        };
                        ops.push(SlideDeltaOp::ReplaceSlide {
                            slide_id,
                            old_digest,
                            new_digest,
                            encoded_slide: payload,
                        });
                    }
                    None => {
                        let payload = if self.slide_blobs.contains_key(&new_digest) || staged.contains(&new_digest) {
                            None
                        } else {
                            staged.insert(new_digest);
                            new_slides_to_store.push((new_digest, slide_ref.clone(), encoded.clone()));
                            Some(encoded)
                        };
                        ops.push(SlideDeltaOp::PutSlide {
                            slide_id,
                            digest: new_digest,
                            encoded_slide: payload,
                        });
                        simulated_order.push(slide_id);
                    }
                }
            }
            let target_order: Vec<u64> = new_order_pairs.iter().map(|(id, _)| *id).collect();
            if simulated_order != target_order {
                ops.push(SlideDeltaOp::ReorderSlides { slide_ids: target_order });
            }

            let parent_tx_id = self.commits.last().map(|c| c.tx_id).unwrap_or(0);
            let parent_state_hash = self.head_state.state_hash;
            let tx_id = parent_tx_id + 1;
            if let Some((d, hdr, raw)) = new_header_to_store {
                self.header_blobs.insert(d, (Arc::new(hdr), raw));
            }
            for (d, sl, raw) in new_slides_to_store {
                self.slide_blobs.insert(d, (Arc::new(sl), raw));
            }
            self.commits.push(JournalCommitRecord {
                tx_id,
                timestamp_us,
                parent_tx_id,
                parent_state_hash,
                new_state_hash,
                ops,
                record_hash: ContentDigest::ZERO,
            });
            self.head_state = BaseMatState {
                header_digest,
                slides: new_order_pairs,
                state_hash: new_state_hash,
            };
            new_state_hash
        }

        pub fn checkout_tx(&self, target_tx_id: u64) -> Deck {
            let target_pos = self.commits.iter().position(|c| c.tx_id == target_tx_id).unwrap();
            let mut state = BaseMatState {
                header_digest: ContentDigest::ZERO,
                slides: Vec::new(),
                state_hash: ContentDigest::ZERO,
            };
            for rec in &self.commits[..=target_pos] {
                for op in &rec.ops {
                    match op {
                        SlideDeltaOp::UpdateDeckHeader { header_digest, .. } => {
                            state.header_digest = *header_digest;
                        }
                        SlideDeltaOp::PutSlide { slide_id, digest, .. } => {
                            assert!(!state.slides.iter().any(|(id, _)| *id == *slide_id));
                            state.slides.push((*slide_id, *digest));
                        }
                        SlideDeltaOp::ReplaceSlide { slide_id, new_digest, .. } => {
                            let e = state.slides.iter_mut().find(|(id, _)| *id == *slide_id).unwrap();
                            e.1 = *new_digest;
                        }
                        SlideDeltaOp::RemoveSlide { slide_id, .. } => {
                            let pos = state.slides.iter().position(|(id, _)| *id == *slide_id).unwrap();
                            state.slides.remove(pos);
                        }
                        SlideDeltaOp::ReorderSlides { slide_ids } => {
                            let mut by_id: BTreeMap<u64, ContentDigest> = state.slides.iter().copied().collect();
                            state.slides = slide_ids.iter().map(|&id| (id, by_id.remove(&id).unwrap())).collect();
                        }
                    }
                }
                state.state_hash = base_state_hash(state.header_digest, &state.slides);
                assert_eq!(state.state_hash, rec.new_state_hash);
            }
            let (header, _) = self.header_blobs.get(&state.header_digest).unwrap();
            let mut deck = Deck::new(header.aspect_ratio).with_theme(header.theme.clone());
            deck.metadata = header.metadata.clone();
            for &(_, digest) in &state.slides {
                let (slide, _) = self.slide_blobs.get(&digest).unwrap();
                deck.insert_slide(deck.slides.len(), (**slide).clone());
            }
            deck
        }
    }

    // ---- Verbatim `origin/master` Keynote/IWA/Snappy importer ----

    fn read_varint(buf: &[u8], mut pos: usize) -> Option<(u64, usize)> {
        let mut val = 0u64;
        let mut shift = 0u32;
        for _ in 0..10 {
            if pos >= buf.len() {
                return None;
            }
            let b = buf[pos];
            pos += 1;
            val |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Some((val, pos));
            }
            shift += 7;
        }
        None
    }

    fn decompress_snappy(input: &[u8]) -> Option<Vec<u8>> {
        let (uncomp_len, mut pos) = read_varint(input, 0)?;
        let target_len = usize::try_from(uncomp_len).ok()?;
        if target_len > MAX_ARCHIVE_MEMBER_BYTES {
            return None;
        }
        let mut out = Vec::with_capacity(target_len.min(64 * 1024));
        while pos < input.len() {
            let tag = input[pos];
            pos += 1;
            match tag & 0x03 {
                0x00 => {
                    let lit_code = (tag >> 2) as usize;
                    let lit_len = if lit_code < 60 {
                        lit_code + 1
                    } else {
                        let extra = lit_code - 59;
                        if pos + extra > input.len() {
                            return None;
                        }
                        let mut n = 0usize;
                        for i in 0..extra {
                            n |= (input[pos + i] as usize) << (8 * i);
                        }
                        pos += extra;
                        n.checked_add(1)?
                    };
                    if pos.checked_add(lit_len)? > input.len() || out.len().saturating_add(lit_len) > target_len {
                        return None;
                    }
                    out.extend_from_slice(&input[pos..pos + lit_len]);
                    pos += lit_len;
                }
                0x01 => {
                    let len = ((tag >> 2) & 0x07) as usize + 4;
                    if pos >= input.len() {
                        return None;
                    }
                    let offset = (((tag >> 5) as usize) << 8) | (input[pos] as usize);
                    pos += 1;
                    if offset == 0 || offset > out.len() || out.len().saturating_add(len) > target_len {
                        return None;
                    }
                    for _ in 0..len {
                        let b = out[out.len() - offset];
                        out.push(b);
                    }
                }
                0x02 => {
                    let len = (tag >> 2) as usize + 1;
                    if pos + 2 > input.len() {
                        return None;
                    }
                    let offset = u16::from_le_bytes([input[pos], input[pos + 1]]) as usize;
                    pos += 2;
                    if offset == 0 || offset > out.len() || out.len().saturating_add(len) > target_len {
                        return None;
                    }
                    for _ in 0..len {
                        let b = out[out.len() - offset];
                        out.push(b);
                    }
                }
                _ => {
                    let len = (tag >> 2) as usize + 1;
                    if pos + 4 > input.len() {
                        return None;
                    }
                    let offset = u32::from_le_bytes([input[pos], input[pos + 1], input[pos + 2], input[pos + 3]]) as usize;
                    pos += 4;
                    if offset == 0 || offset > out.len() || out.len().saturating_add(len) > target_len {
                        return None;
                    }
                    for _ in 0..len {
                        let b = out[out.len() - offset];
                        out.push(b);
                    }
                }
            }
        }
        (out.len() == target_len).then_some(out)
    }

    fn decompress_iwa_payload(raw: &[u8]) -> Vec<u8> {
        if raw.len() >= 4 && raw[0] == 0x00 {
            let mut out = Vec::new();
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
                if chunk_len == 0 || pos.checked_add(chunk_len).map_or(true, |end| end > raw.len()) {
                    decoded_any = false;
                    break;
                }
                if let Some(chunk_out) = decompress_snappy(&raw[pos..pos + chunk_len]) {
                    if out.len().saturating_add(chunk_out.len()) > MAX_ARCHIVE_MEMBER_BYTES {
                        break;
                    }
                    out.extend_from_slice(&chunk_out);
                    decoded_any = true;
                    pos += chunk_len;
                } else {
                    decoded_any = false;
                    break;
                }
            }
            if decoded_any && !out.is_empty() {
                return out;
            }
        }
        raw.to_vec()
    }

    fn is_likely_submessage(slice: &[u8]) -> bool {
        if slice.len() < 2 {
            return false;
        }
        if let Ok(s) = core::str::from_utf8(slice) {
            if !s.is_empty() && s.chars().all(|c| !c.is_control() || c == '\n' || c == '\r' || c == '\t') {
                return false;
            }
        }
        let mut pos = 0usize;
        let mut fields = 0usize;
        while pos < slice.len() {
            let Some((tag, next)) = read_varint(slice, pos) else { return false };
            let field_num = tag >> 3;
            let wire_type = tag & 0x07;
            if field_num == 0 || field_num > 10_000 {
                return false;
            }
            pos = next;
            match wire_type {
                0 => {
                    let Some((_, n)) = read_varint(slice, pos) else { return false };
                    pos = n;
                }
                1 => {
                    if pos + 8 > slice.len() { return false; }
                    pos += 8;
                }
                2 => {
                    let Some((len_u64, n)) = read_varint(slice, pos) else { return false };
                    let Ok(len) = usize::try_from(len_u64) else { return false };
                    pos = n;
                    if pos.saturating_add(len) > slice.len() { return false; }
                    pos += len;
                }
                5 => {
                    if pos + 4 > slice.len() { return false; }
                    pos += 4;
                }
                _ => return false,
            }
            fields += 1;
        }
        pos == slice.len() && fields > 0
    }

    fn is_meaningful(s: &str) -> bool {
        if s.is_empty() || s.len() > 8192 {
            return false;
        }
        if s.chars().any(|c| c.is_control() && c != '\n' && c != '\r' && c != '\t') {
            return false;
        }
        if !s.chars().any(|c| c.is_alphanumeric()) {
            return false;
        }
        let prefixes = [
            "TSP.", "TSWP.", "TSS.", "TSD.", "TSCH.", "TSCE.", "KN.", "TSK.", "com.apple.",
            "Helvetica", "SFPro", "PingFang", "TimesNewRoman", "CourierNew", "Arial",
            "LucidaGrande", "AppleColorEmoji",
        ];
        if prefixes.iter().any(|p| s.starts_with(p)) {
            return false;
        }
        let b = s.as_bytes();
        if b.len() == 36
            && b[8] == b'-'
            && b[13] == b'-'
            && b[18] == b'-'
            && b[23] == b'-'
            && b.iter().all(|&c| c == b'-' || c.is_ascii_hexdigit())
        {
            return false;
        }
        true
    }

    fn scan_proto_strings(buf: &[u8], depth: usize, out: &mut Vec<String>) {
        if depth > 16 || out.len() >= 256 {
            return;
        }
        let mut pos = 0usize;
        while pos < buf.len() && out.len() < 256 {
            let Some((tag, next)) = read_varint(buf, pos) else { break };
            let field_num = tag >> 3;
            let wire_type = tag & 0x07;
            if field_num == 0 {
                break;
            }
            pos = next;
            match wire_type {
                0 => {
                    let Some((_, n)) = read_varint(buf, pos) else { break };
                    pos = n;
                }
                1 => {
                    if pos + 8 > buf.len() { break; }
                    pos += 8;
                }
                2 => {
                    let Some((len_u64, n)) = read_varint(buf, pos) else { break };
                    let Ok(len) = usize::try_from(len_u64) else { break };
                    pos = n;
                    if pos.saturating_add(len) > buf.len() { break; }
                    let slice = &buf[pos..pos + len];
                    pos += len;
                    if is_likely_submessage(slice) {
                        scan_proto_strings(slice, depth + 1, out);
                    } else if let Ok(s) = core::str::from_utf8(slice) {
                        let clean = s.trim();
                        if is_meaningful(clean) {
                            for line in clean.lines() {
                                let l = line.trim();
                                if is_meaningful(l) {
                                    out.push(l.to_string());
                                }
                            }
                        }
                    }
                }
                5 => {
                    if pos + 4 > buf.len() { break; }
                    pos += 4;
                }
                _ => break,
            }
        }
    }

    fn parse_message_info_length(msg_info: &[u8]) -> Option<usize> {
        let mut pos = 0usize;
        let mut msg_len = None;
        while pos < msg_info.len() {
            let (tag, next) = read_varint(msg_info, pos)?;
            pos = next;
            match tag & 0x07 {
                0 => {
                    let (val, n) = read_varint(msg_info, pos)?;
                    pos = n;
                    if (tag >> 3) == 3 {
                        msg_len = usize::try_from(val).ok();
                    }
                }
                1 => {
                    if pos + 8 > msg_info.len() { return None; }
                    pos += 8;
                }
                2 => {
                    let (len_u64, n) = read_varint(msg_info, pos)?;
                    let len = usize::try_from(len_u64).ok()?;
                    pos = n.checked_add(len)?;
                    if pos > msg_info.len() { return None; }
                }
                5 => {
                    if pos + 4 > msg_info.len() { return None; }
                    pos += 4;
                }
                _ => return None,
            }
        }
        msg_len
    }

    fn parse_archive_info_lengths(info: &[u8]) -> Vec<usize> {
        let mut lengths = Vec::new();
        let mut pos = 0usize;
        while pos < info.len() {
            let Some((tag, next)) = read_varint(info, pos) else { return Vec::new() };
            pos = next;
            match tag & 0x07 {
                0 => {
                    let Some((_, n)) = read_varint(info, pos) else { return Vec::new() };
                    pos = n;
                }
                1 => {
                    if pos + 8 > info.len() { return Vec::new(); }
                    pos += 8;
                }
                2 => {
                    let Some((len_u64, n)) = read_varint(info, pos) else { return Vec::new() };
                    let Ok(len) = usize::try_from(len_u64) else { return Vec::new() };
                    pos = n;
                    if pos.saturating_add(len) > info.len() { return Vec::new(); }
                    if (tag >> 3) == 2 {
                        if let Some(ml) = parse_message_info_length(&info[pos..pos + len]) {
                            lengths.push(ml);
                        }
                    }
                    pos += len;
                }
                5 => {
                    if pos + 4 > info.len() { return Vec::new(); }
                    pos += 4;
                }
                _ => return Vec::new(),
            }
        }
        lengths
    }

    fn extract_iwa_strings(raw_iwa: &[u8]) -> Vec<String> {
        let stream = decompress_iwa_payload(raw_iwa);
        let mut messages = Vec::new();
        let mut pos = 0usize;
        while pos < stream.len() && messages.len() < MAX_SLIDES * 8 {
            let Some((info_len_u64, after_len)) = read_varint(&stream, pos) else { break };
            let Ok(info_len) = usize::try_from(info_len_u64) else { break };
            if info_len == 0 || after_len.saturating_add(info_len) > stream.len() { break; }
            let plens = parse_archive_info_lengths(&stream[after_len..after_len + info_len]);
            if plens.is_empty() { break; }
            let mut cursor = after_len + info_len;
            let mut ok = true;
            for plen in plens {
                if cursor.saturating_add(plen) > stream.len() { ok = false; break; }
                messages.push(&stream[cursor..cursor + plen]);
                cursor += plen;
            }
            if !ok || cursor <= pos { break; }
            pos = cursor;
        }
        if pos != stream.len() && messages.is_empty() {
            messages.push(&stream);
        }
        let mut out = Vec::new();
        for msg in messages {
            scan_proto_strings(msg, 0, &mut out);
            if out.len() >= 256 { break; }
        }
        if out.is_empty() {
            scan_proto_strings(&stream, 0, &mut out);
        }
        let mut deduped = Vec::new();
        for item in out {
            if deduped.last().map_or(true, |p| p != &item) {
                deduped.push(item);
            }
        }
        deduped
    }

    fn natural_cmp(a: &str, b: &str) -> core::cmp::Ordering {
        let mut ia = a.as_bytes();
        let mut ib = b.as_bytes();
        while !ia.is_empty() && !ib.is_empty() {
            if ia[0].is_ascii_digit() && ib[0].is_ascii_digit() {
                let na = ia.iter().take_while(|c| c.is_ascii_digit()).count();
                let nb = ib.iter().take_while(|c| c.is_ascii_digit()).count();
                let va = core::str::from_utf8(&ia[..na]).ok().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                let vb = core::str::from_utf8(&ib[..nb]).ok().and_then(|s| s.parse::<u64>().ok()).unwrap_or(0);
                match va.cmp(&vb) {
                    core::cmp::Ordering::Equal => {
                        ia = &ia[na..];
                        ib = &ib[nb..];
                    }
                    o => return o,
                }
            } else {
                match ia[0].cmp(&ib[0]) {
                    core::cmp::Ordering::Equal => {
                        ia = &ia[1..];
                        ib = &ib[1..];
                    }
                    o => return o,
                }
            }
        }
        ia.len().cmp(&ib.len())
    }

    pub fn import_keynote_with_stats(bytes: &[u8]) -> Result<(Deck, KeynoteImportStats)> {
        let archive = sex_archive::Archive::open(bytes).map_err(|_| Error::InvalidFormat)?;
        let mut total_extracted = 0usize;
        let mut deck = Deck::new(AspectRatio::Ratio16x9);

        if let Some(pb) = extract_archive_file(&archive, "Metadata/Properties.plist", &mut total_extracted) {
            if let Ok(ps) = core::str::from_utf8(&pb) {
                if let Ok(root) = XmlNode::parse(ps) {
                    let mut dicts = Vec::new();
                    root.find_all("dict", &mut dicts);
                    for dict in dicts {
                        let mut cur_key: Option<String> = None;
                        for child in &dict.children {
                            if child.name == "key" {
                                cur_key = Some(child.text.trim().to_string());
                            } else if let Some(key) = cur_key.take() {
                                if child.name == "string" {
                                    let val = child.text.trim();
                                    if val.is_empty() { continue; }
                                    let lk = key.to_ascii_lowercase();
                                    if lk == "title" || lk == "ksfwpdocumenttitle" || lk == "kmditemtitle" {
                                        if deck.metadata.title.is_empty() { deck.metadata.title = val.to_string(); }
                                    } else if lk == "author" || lk == "creator" || lk == "kmditemauthors" {
                                        if deck.metadata.author.is_empty() { deck.metadata.author = val.to_string(); }
                                    } else if lk == "comment" || lk == "description" || lk == "kmditemdescription" {
                                        if deck.metadata.description.is_empty() { deck.metadata.description = val.to_string(); }
                                    } else if lk == "date" || lk == "creationdate" {
                                        if deck.metadata.date.is_empty() { deck.metadata.date = val.to_string(); }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if let Some(meta_iwa) = extract_archive_file(&archive, "Index/Metadata.iwa", &mut total_extracted) {
            let meta_texts = extract_iwa_strings(&meta_iwa);
            if deck.metadata.title.is_empty() {
                if let Some(first) = meta_texts.first() {
                    if first.len() <= 120 {
                        deck.metadata.title = first.clone();
                    }
                }
            }
        }

        let mut slide_iwa_paths: Vec<String> = archive
            .entries()
            .iter()
            .filter(|e| {
                if e.is_dir() { return false; }
                let l = e.path.to_ascii_lowercase();
                if !l.starts_with("index/") || !l.ends_with(".iwa") { return false; }
                let f = &l["index/".len()..];
                f.starts_with("slide") && !f.contains("master") && !f.contains("theme")
            })
            .map(|e| e.path.clone())
            .collect();
        slide_iwa_paths.sort_by(|a, b| natural_cmp(a, b));
        slide_iwa_paths.truncate(MAX_SLIDES);

        let w = deck.width();
        let h = deck.height();
        for (idx, path) in slide_iwa_paths.iter().enumerate() {
            if let Some(iwa) = extract_archive_file(&archive, path, &mut total_extracted) {
                let texts = extract_iwa_strings(&iwa);
                if !texts.is_empty() {
                    let layout = if idx == 0 && texts.len() <= 2 { SlideLayout::TitleSlide } else { SlideLayout::TitleAndBody };
                    let mut slide = Slide::new((idx + 1) as u64, layout);
                    let mx = w * 0.08;
                    let my = h * 0.08;
                    let cw = w - mx * 2.0;
                    if let Some(title) = texts.first() {
                        slide.title = title.clone();
                        let mut tb = TextBox::new(Rect::new(mx, my, cw, h * 0.16));
                        let mut p = Paragraph::new();
                        p.push_run(TextRun::plain(title.clone(), 48.0).bold());
                        tb.paragraphs.push(p);
                        slide.add_element(SlideElement::TextBox(tb));
                    }
                    if texts.len() > 1 {
                        let by = my + h * 0.20;
                        let bh = h - by - my;
                        let mut tb = TextBox::new(Rect::new(mx, by, cw, bh));
                        for line in &texts[1..] {
                            if let Some(b) = line.strip_prefix("- ").or_else(|| line.strip_prefix("• ")) {
                                tb.paragraphs.push(Paragraph::bullet(b, 26.0, 1));
                            } else {
                                tb.paragraphs.push(Paragraph::from_text(line.clone(), 26.0));
                            }
                        }
                        slide.add_element(SlideElement::TextBox(tb));
                    }
                    deck.slides.push(slide);
                }
            }
        }
        let text_slides = deck.slides.len();

        let mut data_img_paths: Vec<String> = archive
            .entries()
            .iter()
            .filter(|e| {
                if e.is_dir() { return false; }
                let l = e.path.to_ascii_lowercase();
                l.starts_with("data/")
                    && (l.ends_with(".png") || l.ends_with(".jpg") || l.ends_with(".jpeg") || l.ends_with(".webp") || l.ends_with(".gif"))
            })
            .map(|e| e.path.clone())
            .collect();
        data_img_paths.sort_by(|a, b| natural_cmp(a, b));
        data_img_paths.truncate(64);

        let mut extracted_images = 0usize;
        let mut decoded = Vec::new();
        for p in data_img_paths {
            if let Some(b) = extract_archive_file(&archive, &p, &mut total_extracted) {
                if sex_image::decode(&b, &sex_image::Limits::PHOTO).is_ok() {
                    decoded.push(b);
                }
            }
        }
        if !decoded.is_empty() {
            if deck.slides.is_empty() {
                for (idx, img_bytes) in decoded.into_iter().enumerate() {
                    let mut slide = Slide::new((idx + 1) as u64, SlideLayout::Blank);
                    if idx == 0 && !deck.metadata.title.is_empty() {
                        slide.title = deck.metadata.title.clone();
                    } else {
                        slide.title = format!("Slide {}", idx + 1);
                    }
                    slide.add_element(SlideElement::Image(ImageElement::new(
                        Rect::new(w * 0.08, h * 0.12, w * 0.84, h * 0.78),
                        img_bytes,
                        FitMode::Contain,
                    )));
                    deck.slides.push(slide);
                    extracted_images += 1;
                }
            } else {
                for (idx, img_bytes) in decoded.into_iter().enumerate() {
                    if idx < deck.slides.len() {
                        for el in &mut deck.slides[idx].elements {
                            if let SlideElement::TextBox(tb) = el {
                                if tb.bounds.y > h * 0.20 && tb.bounds.w > w * 0.50 {
                                    tb.bounds.w = w * 0.44;
                                }
                            }
                        }
                        deck.slides[idx].add_element(SlideElement::Image(ImageElement::new(
                            Rect::new(w * 0.56, h * 0.24, w * 0.36, h * 0.64),
                            img_bytes,
                            FitMode::Contain,
                        )));
                        extracted_images += 1;
                    } else {
                        let slide_num = deck.slides.len() + 1;
                        let mut slide = Slide::new(slide_num as u64, SlideLayout::Blank);
                        slide.title = format!("Slide {}", slide_num);
                        slide.add_element(SlideElement::Image(ImageElement::new(
                            Rect::new(w * 0.08, h * 0.12, w * 0.84, h * 0.78),
                            img_bytes,
                            FitMode::Contain,
                        )));
                        deck.slides.push(slide);
                        extracted_images += 1;
                    }
                }
            }
        }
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
            used_preview_fallback: false,
        };
        Ok((deck, stats))
    }
}

// ============================================================================
// Rich fixture builders
// ============================================================================

fn build_rich_pptx_deck(slide_count: usize) -> Deck {
    let mut deck = Deck::new(AspectRatio::Ratio16x9).with_theme(Theme::burlesque_velvet());
    for i in 0..slide_count {
        let s = deck.add_slide(SlideLayout::Blank);
        s.elements.clear();
        s.title = format!("Slide {} — Architecture & Benchmarks", i + 1);
        s.transition = match i % 6 {
            0 => Transition::Dissolve,
            1 => Transition::PushLeft,
            2 => Transition::PushRight,
            3 => Transition::WipeRight,
            4 => Transition::ZoomIn,
            _ => Transition::Fade,
        };

        let mut tb = TextBox::new(Rect::new(80.0, 60.0, 1760.0, 140.0));
        let mut tp = Paragraph::new();
        tp.alignment = TextAlign::Center;
        tp.push_run(TextRun::plain(s.title.clone(), 44.0).bold());
        tp.push_run(
            TextRun::plain(" <fast & safe>", 28.0)
                .italic()
                .with_color(Color::rgb(0x38, 0xBD, 0xF8)),
        );
        tb.paragraphs.push(tp);
        s.add_element(SlideElement::TextBox(tb));

        let mut body = TextBox::new(Rect::new(80.0, 220.0, 900.0, 520.0));
        for b in 0..5 {
            let mut p = Paragraph::new();
            p.bullet_level = (b % 3) as u8 + 1;
            p.push_run(TextRun::plain(format!("Bullet {b}: "), 24.0).bold());
            p.push_run(TextRun::plain(
                format!("Zero-alloc XML & ZIP pipeline on slide {} with 'quotes' & \"entities\".", i + 1),
                22.0,
            ));
            body.paragraphs.push(p);
        }
        s.add_element(SlideElement::TextBox(body));

        s.add_element(SlideElement::Shape(Shape {
            kind: match i % 4 {
                0 => ShapeKind::RoundedRect { radius: 16.0 },
                1 => ShapeKind::Ellipse,
                2 => ShapeKind::Arrow,
                _ => ShapeKind::Rect,
            },
            bounds: Rect::new(1020.0, 220.0, 320.0, 180.0),
            fill: Some(Color::rgb(0x1E, 0x29, 0x3B)),
            stroke: Some(StrokeStyle {
                color: Color::rgb(0xF4, 0x3F, 0x5E),
                width: 3.0,
            }),
            magic_key: None,
        }));
        s.add_element(SlideElement::Shape(Shape {
            kind: ShapeKind::Line,
            bounds: Rect::new(80.0, 780.0, 1760.0, 0.0),
            fill: None,
            stroke: Some(StrokeStyle {
                color: Color::rgb(0x94, 0xA3, 0xB8),
                width: 2.0,
            }),
            magic_key: None,
        }));

        let mut tbl = TableElement::new(Rect::new(1020.0, 420.0, 820.0, 300.0), 4, 3);
        for r in 0..4 {
            for c in 0..3 {
                let mut cell = TableCell::new(format!("S{}R{}C{} & <ok>", i + 1, r, c));
                cell.bold = r == 0;
                tbl.set_cell(r, c, cell);
            }
        }
        s.add_element(SlideElement::Table(tbl));

        if i % 5 == 0 {
            s.add_element(SlideElement::Image(ImageElement::new(
                Rect::new(1400.0, 220.0, 200.0, 180.0),
                make_valid_png(),
                FitMode::Contain,
            )));
        }
        if i % 8 == 0 {
            let mut s1 = ChartSeries::new("Throughput", vec![12.5, 48.0, 96.5]);
            s1.color = Some(Color::rgb(0x25, 0x63, 0xEB));
            let cats = vec!["Q1".into(), "Q2".into(), "Q3".into()];
            let mut ch = ChartElement::new(
                Rect::new(1020.0, 790.0, 820.0, 220.0),
                ChartKind::Column,
                cats,
                vec![s1],
            );
            ch.data.title = Some(format!("Metrics {}", i + 1));
            s.add_element(SlideElement::Chart(ch));
        }

        s.set_speaker_notes(format!("Notes for slide {}\nSecond line & check <tag>", i + 1));
    }
    deck
}

fn build_rich_journal_deck(slide_count: usize, with_decoded_images: bool) -> Deck {
    let mut deck = Deck::new(AspectRatio::Ratio16x9).with_theme(Theme::burlesque_velvet());
    deck.metadata.title = String::from("CoW Journal Benchmark Deck");
    deck.metadata.author = String::from("Burlesque Engine");
    for i in 0..slide_count {
        let mut s = Slide::new((i + 1) as u64, SlideLayout::TwoColumn);
        s.title = format!("Slide {:03}: Content-Addressed CoW Delta", i + 1);
        s.set_speaker_notes(format!("Cue for slide {}", i + 1));
        s.transition = Transition::MagicMove;
        s.transition_duration_ms = 500;
        s.background_override = Some(Background::Gradient(
            Color::rgb(0x0B, 0x11, 0x20),
            Color::rgb(0x1E, 0x29, 0x3B),
        ));
        s.add_element_with_meta(
            SlideElement::TextBox(
                TextBox::new(Rect::new(60.0, 80.0, 1200.0, 180.0))
                    .with_paragraph(Paragraph {
                        runs: vec![
                            TextRun::plain(format!("Heading {} ", i + 1), 36.0).bold(),
                            TextRun::plain("with zero-alloc streaming BLAKE3", 28.0).italic(),
                        ],
                        bullet_level: 1,
                        alignment: TextAlign::Left,
                        line_spacing: 1.3,
                    })
                    .with_magic_key(format!("hdr-{i}")),
            ),
            ElementMeta::new()
                .with_id(format!("el-{i}"))
                .with_morph_key(format!("hdr-{i}"))
                .with_rotation(0.0)
                .with_opacity(1.0),
        );
        let mut tbl = TableElement::new(Rect::new(60.0, 300.0, 900.0, 240.0), 3, 3);
        for r in 0..3 {
            for c in 0..3 {
                tbl.set_cell(r, c, TableCell::new(format!("cell_{i}_{r}_{c}")));
            }
        }
        s.add_element(SlideElement::Table(tbl));
        s.add_element(SlideElement::Code(
            CodeBlock::new(
                Rect::new(1000.0, 300.0, 840.0, 240.0),
                format!("fn slide_{i}() -> u64 {{ {} }}", i * 42),
            )
            .with_language("rust"),
        ));
        if with_decoded_images {
            let mut pixels = Vec::with_capacity(64 * 64);
            for p in 0..(64 * 64) {
                pixels.push(0xFF00_0000 | (((i * 17 + p) as u32) & 0x00FF_FFFF));
            }
            let img = Image {
                width: 64,
                height: 64,
                pixels,
            };
            let mut ie = ImageElement::from_image(
                Rect::new(1000.0, 580.0, 320.0, 320.0),
                img,
                FitMode::Contain,
            );
            ie.data = make_valid_png();
            s.add_element(SlideElement::Image(ie));
        }
        s.add_build(
            BuildStep::new(0, BuildEffect::PopScale)
                .with_duration(300)
                .with_trigger(BuildTrigger::AfterPrevious { delay_ms: 100 }),
        );
        s.set_build_delay_ms(0, 100);
        deck.insert_slide(deck.slides.len(), s);
    }
    deck
}

// ---- Snappy & IWA protobuf synthetic builder ----

fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn proto_bytes_field(out: &mut Vec<u8>, field_num: u64, payload: &[u8]) {
    write_varint(out, (field_num << 3) | 2);
    write_varint(out, payload.len() as u64);
    out.extend_from_slice(payload);
}

fn proto_varint_field(out: &mut Vec<u8>, field_num: u64, val: u64) {
    write_varint(out, field_num << 3);
    write_varint(out, val);
}

/// Encode raw bytes into a valid Snappy block exercising literals, RLE (offset=1),
/// overlapping backrefs (offset < len), and non-overlapping backrefs (offset >= len).
fn snappy_compress_block(src: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    write_varint(&mut out, src.len() as u64);
    let mut pos = 0usize;
    let mut lit_start = 0usize;

    let flush_lit = |out: &mut Vec<u8>, slice: &[u8]| {
        if slice.is_empty() {
            return;
        }
        let n = slice.len() - 1;
        if n < 60 {
            out.push((n as u8) << 2);
        } else if n < 256 {
            out.push(60 << 2);
            out.push(n as u8);
        } else {
            out.push(61 << 2);
            out.extend_from_slice(&(n as u16).to_le_bytes());
        }
        out.extend_from_slice(slice);
    };

    while pos < src.len() {
        // Look for a match in the previous 256 bytes (including offset=1 RLE and overlapping patterns).
        let mut best_off = 0usize;
        let mut best_len = 0usize;
        if pos >= 1 {
            let max_off = pos.min(256);
            for off in 1..=max_off {
                let mut mlen = 0usize;
                let cap = (src.len() - pos).min(64);
                while mlen < cap && src[pos + mlen] == src[pos + mlen - off] {
                    mlen += 1;
                }
                if mlen >= 4 && mlen > best_len {
                    best_len = mlen;
                    best_off = off;
                    if mlen == 64 {
                        break;
                    }
                }
            }
        }
        if best_len >= 4 {
            flush_lit(&mut out, &src[lit_start..pos]);
            if best_off < 2048 && best_len <= 11 {
                // 1-byte offset copy (tag type 1)
                let len_code = (best_len - 4) as u8;
                let off_hi = ((best_off >> 8) as u8) & 0x07;
                out.push(0x01 | (len_code << 2) | (off_hi << 5));
                out.push((best_off & 0xFF) as u8);
            } else {
                // 2-byte offset copy (tag type 2)
                let len_code = (best_len - 1) as u8;
                out.push(0x02 | (len_code << 2));
                out.extend_from_slice(&(best_off as u16).to_le_bytes());
            }
            pos += best_len;
            lit_start = pos;
        } else {
            pos += 1;
        }
    }
    flush_lit(&mut out, &src[lit_start..src.len()]);
    out
}

fn wrap_iwa_snappy_frames(uncompressed: &[u8], chunk_size: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in uncompressed.chunks(chunk_size) {
        let comp = snappy_compress_block(chunk);
        let len = comp.len();
        out.push(0x00);
        out.push((len & 0xFF) as u8);
        out.push(((len >> 8) & 0xFF) as u8);
        out.push(((len >> 16) & 0xFF) as u8);
        out.extend_from_slice(&comp);
    }
    out
}

fn wrap_iwa_archive_info(messages: &[&[u8]]) -> Vec<u8> {
    let mut archive_info = Vec::new();
    proto_varint_field(&mut archive_info, 1, 100);
    for msg in messages {
        let mut msg_info = Vec::new();
        proto_varint_field(&mut msg_info, 1, 2001);
        proto_varint_field(&mut msg_info, 3, msg.len() as u64);
        proto_bytes_field(&mut archive_info, 2, &msg_info);
    }
    let mut out = Vec::new();
    write_varint(&mut out, archive_info.len() as u64);
    out.extend_from_slice(&archive_info);
    for msg in messages {
        out.extend_from_slice(msg);
    }
    out
}

fn build_synthetic_keynote_bundle(slide_count: usize) -> Vec<u8> {
    let mut b = sex_archive::ArchiveBuilder::new(sex_archive::OutputFormat::Zip);

    let plist = r#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0">
<dict>
  <key>Title</key>
  <string>Keynote &amp; Moonshot Deck</string>
  <key>Author</key>
  <string>Burlesque Engineer</string>
  <key>Description</key>
  <string>Snappy IWA &amp; Protobuf Benchmark</string>
</dict>
</plist>"#;
    b.add_file(
        "Metadata/Properties.plist",
        plist.len() as u64,
        0,
        sex_archive::VecReader::new(plist.as_bytes().to_vec()),
    )
    .unwrap();

    // Add 80 dummy non-slide entries to stress path matching & case-insensitive checks
    for k in 0..80 {
        let name = format!("Index/MasterSlide{k}.iwa");
        let payload = b"dummy".to_vec();
        b.add_file(&name, payload.len() as u64, 0, sex_archive::VecReader::new(payload))
            .unwrap();
    }

    for s in 0..slide_count {
        // Deeply nested protobuf message with repeated strings, Apple noise, UUIDs, and RLE/overlapping runs.
        let mut inner = Vec::new();
        proto_bytes_field(&mut inner, 1, b"TSP.ObjectReference");
        proto_bytes_field(&mut inner, 2, b"HelveticaNeue-Bold");
        proto_bytes_field(&mut inner, 3, b"550e8400-e29b-41d4-a716-446655440000");
        let title = format!("Keynote Slide {} Overview", s + 1);
        proto_bytes_field(&mut inner, 4, title.as_bytes());
        for bullet in 0..10 {
            let line = format!(
                "- Bullet {}: repeated repeated repeated pattern {} with alpha beta gamma",
                bullet + 1,
                s + 1
            );
            proto_bytes_field(&mut inner, 5, line.as_bytes());
        }
        // Add a repetitive binary blob inside a field to exercise Snappy RLE + backrefs heavily
        let mut pad = vec![0x00u8; 512];
        for (idx, byte) in pad.iter_mut().enumerate() {
            if idx >= 256 {
                *byte = (idx % 7) as u8;
            }
        }
        proto_bytes_field(&mut inner, 9, &pad);

        // Wrap 3 levels deep to stress protobuf recursion
        let mut lvl2 = Vec::new();
        proto_varint_field(&mut lvl2, 1, s as u64);
        proto_bytes_field(&mut lvl2, 2, &inner);
        let mut lvl3 = Vec::new();
        proto_varint_field(&mut lvl3, 1, 77);
        proto_bytes_field(&mut lvl3, 2, &lvl2);

        let stream = wrap_iwa_archive_info(&[&lvl3]);
        let framed = wrap_iwa_snappy_frames(&stream, 512);
        let path = format!("Index/Slide-{}.iwa", s + 1);
        b.add_file(&path, framed.len() as u64, 0, sex_archive::VecReader::new(framed))
            .unwrap();
    }

    let png = make_valid_png();
    for img_idx in 0..4 {
        let path = format!("Data/photo-{}.png", img_idx + 1);
        b.add_file(&path, png.len() as u64, 0, sex_archive::VecReader::new(png.clone()))
            .unwrap();
    }

    let mut out = Vec::new();
    b.write(&mut out, &mut sex_archive::no_progress).unwrap();
    out
}

// ============================================================================
// 1. Exact Structural & Round-Trip Parity Tests
// ============================================================================

#[test]
fn test_pptx_import_export_exact_parity_against_baseline() {
    let deck = build_rich_pptx_deck(12);

    // 1. Baseline export -> compare baseline import vs optimized import
    let base_zip = baseline::export_pptx(&deck).expect("baseline export");
    let imported_base = baseline::import_pptx(&base_zip).expect("baseline import");
    let imported_opt = import_pptx(&base_zip).expect("optimized import");
    assert_eq!(
        imported_opt, imported_base,
        "optimized import_pptx must match baseline import_pptx structurally on baseline ZIP"
    );

    // 2. Optimized export -> verify BOTH sex_archive (baseline import) AND FastZip (optimized import)
    //    read it identically and validate every CRC32 via crc32fast!
    let opt_zip = export_pptx(&deck).expect("optimized export");
    let opt_reimported_by_base =
        baseline::import_pptx(&opt_zip).expect("sex_archive/baseline reads optimized export");
    let opt_reimported_by_opt =
        import_pptx(&opt_zip).expect("optimized import reads optimized export");
    assert_eq!(
        opt_reimported_by_opt, opt_reimported_by_base,
        "FastZip and sex_archive must produce identical Deck from optimized export"
    );
    assert_eq!(
        opt_reimported_by_opt, imported_base,
        "optimized export+import must match baseline export+import structurally"
    );
}

#[test]
fn test_pptx_style_refs_groups_entities_and_layout_inheritance_parity() {
    let ns = "xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\"";
    let rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
    let slide1 = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<p:sld {ns}>
  <p:cSld>
    <p:spTree>
      <p:sp>
        <p:nvSpPr><p:cNvPr id="2" name="Title"/><p:cNvSpPr/><p:nvPr><p:ph type="ctrTitle"/></p:nvPr></p:nvSpPr>
        <p:spPr/>
        <p:txBody><a:bodyPr/><a:p><a:r><a:rPr sz="3600" b="1"/><a:t>Hello &amp; &lt;World&gt; &#65; &#x21;</a:t></a:r></a:p></p:txBody>
      </p:sp>
      <p:grpSp>
        <p:sp>
          <p:nvSpPr><p:cNvPr id="3" name="Themed"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
          <p:spPr><a:xfrm><a:off x="914400" y="914400"/><a:ext cx="1828800" cy="914400"/></a:xfrm><a:prstGeom prst="roundRect"><a:avLst/></a:prstGeom></p:spPr>
          <p:style>
            <a:lnRef idx="2"><a:schemeClr val="accent2"><a:shade val="50000"/></a:schemeClr></a:lnRef>
            <a:fillRef idx="1"><a:schemeClr val="accent1"/></a:fillRef>
          </p:style>
          <p:txBody><a:bodyPr/><a:p><a:r><a:t><![CDATA[Raw <CDATA> & text]]></a:t></a:r></a:p></p:txBody>
        </p:sp>
        <p:cxnSp>
          <p:nvCxnSpPr><p:cNvPr id="4" name="Conn"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>
          <p:spPr><a:xfrm><a:off x="100000" y="200000"/><a:ext cx="500000" cy="0"/></a:xfrm></p:spPr>
        </p:cxnSp>
      </p:grpSp>
    </p:spTree>
  </p:cSld>
  <p:transition><p:push dir="r"/></p:transition>
</p:sld>"#
    );
    let layout = format!(
        r#"<p:sldLayout {ns}><p:cSld><p:spTree>
      <p:sp><p:nvSpPr><p:cNvPr id="2" name="T"/><p:cNvSpPr/><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>
        <p:spPr><a:xfrm><a:off x="457200" y="274638"/><a:ext cx="8229600" cy="1143000"/></a:xfrm></p:spPr></p:sp>
    </p:spTree></p:cSld></p:sldLayout>"#
    );
    let files: Vec<(&str, String)> = vec![
        ("ppt/presentation.xml", format!("<p:presentation {ns}><p:sldIdLst><p:sldId id=\"256\" r:id=\"rId1\"/></p:sldIdLst><p:sldSz cx=\"9144000\" cy=\"6858000\"/></p:presentation>")),
        ("ppt/_rels/presentation.xml.rels", format!("<Relationships><Relationship Id=\"rId1\" Type=\"{rel}/slide\" Target=\"slides/slide1.xml\"/></Relationships>")),
        ("ppt/slides/slide1.xml", slide1),
        ("ppt/slides/_rels/slide1.xml.rels", format!("<Relationships><Relationship Id=\"rId1\" Type=\"{rel}/slideLayout\" Target=\"../slideLayouts/slideLayout1.xml\"/></Relationships>")),
        ("ppt/slideLayouts/slideLayout1.xml", layout),
        ("ppt/theme/theme1.xml", "<a:theme name=\"Test\"><a:themeElements><a:clrScheme name=\"C\"><a:dk1><a:srgbClr val=\"112233\"/></a:dk1><a:lt1><a:srgbClr val=\"F8F9FA\"/></a:lt1><a:accent1><a:srgbClr val=\"AA44CC\"/></a:accent1><a:accent2><a:srgbClr val=\"22CC88\"/></a:accent2></a:clrScheme></a:themeElements></a:theme>".into()),
    ];
    let mut b = sex_archive::ArchiveBuilder::new(sex_archive::OutputFormat::Zip);
    for (n, x) in &files {
        b.add_file(n, x.len() as u64, 0, sex_archive::VecReader::new(x.as_bytes().to_vec()))
            .unwrap();
    }
    let mut zip = Vec::new();
    b.write(&mut zip, &mut sex_archive::no_progress).unwrap();

    let base = baseline::import_pptx(&zip).unwrap();
    let opt = import_pptx(&zip).unwrap();
    assert_eq!(opt, base);
    assert_eq!(opt.slides[0].title, "Hello & <World> A !");
    assert_eq!(opt.slides[0].transition, Transition::PushRight);
}

#[test]
fn test_pptx_theme_name_xml_escaping_bugfix() {
    let mut deck = build_rich_pptx_deck(2);
    deck.theme.name = String::from("Black & <Gold> \"2026\" 'Pro'");
    let bytes = export_pptx(&deck).expect("export with special chars in theme name");
    let back = import_pptx(&bytes).expect("re-import succeeds with valid escaped theme XML");
    assert_eq!(back.slide_count(), 2);
    assert_eq!(back.theme.palette.primary_accent, deck.theme.palette.primary_accent);
}

#[test]
fn test_cow_journal_exact_digest_wal_and_deep_history_parity() {
    let mut deck = build_rich_journal_deck(24, true);

    // 1. Streaming hash_slide / hash_header / hash_deck must equal encode + hash bit-for-bit!
    for slide in &deck.slides {
        assert_eq!(
            CoWSlideJournal::hash_slide(slide),
            baseline::BaselineJournal::hash_slide(slide),
            "streaming hash_slide mismatch on slide {}",
            slide.id
        );
        let enc = encode_slide(slide);
        assert_eq!(decode_slide(&enc).unwrap(), *slide);
    }
    let hdr = DeckHeader::from_deck(&deck);
    assert_eq!(
        CoWSlideJournal::hash_header(&hdr),
        ContentDigest::hash_bytes(&encode_deck_header(&hdr))
    );
    assert_eq!(
        decode_deck_header(&encode_deck_header(&hdr)).unwrap(),
        hdr
    );
    assert_eq!(
        CoWSlideJournal::hash_deck(&deck),
        baseline::BaselineJournal::hash_deck(&deck)
    );

    // 2. Drive 40 commits across multiple checkpoint strides (16, 32) exercising edits,
    //    reverts (dedup), reorders, deletes, inserts, and theme updates.
    let mut opt_j = CoWSlideJournal::from_deck(&deck, 1_000).unwrap();
    let mut base_j = baseline::BaselineJournal::new();
    let h1 = base_j.commit_deck(&deck, 1_000);
    assert_eq!(opt_j.head_state_hash(), h1);

    let mut snapshots = vec![deck.clone()];
    for step in 2..=40u64 {
        match step % 5 {
            0 => {
                // Reorder
                deck.move_slide(0, deck.slides.len() - 1);
            }
            1 => {
                // Revert slide 0 to snapshot 0's slide 0 (CoW dedup)
                let id = deck.slides[0].id;
                if let Some(orig) = snapshots[0].slides.iter().find(|s| s.id == id) {
                    deck.slides[0] = orig.clone();
                } else {
                    deck.slides[0].title = format!("Step {step}");
                }
            }
            2 => {
                // Theme / metadata change
                deck.metadata.description = format!("Revision {step}");
                let idx = (step as usize) % deck.slides.len();
                deck.slides[idx].title = format!("Edited at tx {step}");
            }
            3 if deck.slides.len() > 10 => {
                // Delete and insert a new slide
                deck.remove_slide(2);
                let new_slide = Slide::new(1000 + step, SlideLayout::TitleSlide);
                deck.insert_slide(deck.slides.len(), new_slide);
            }
            _ => {
                let idx = (step as usize) % deck.slides.len();
                deck.slides[idx].title = format!("In-place update {step}");
                deck.slides[idx].set_speaker_notes(format!("Notes {step}"));
            }
        }
        let r_opt = opt_j.commit_deck(&deck, step * 1_000).unwrap();
        let h_base = base_j.commit_deck(&deck, step * 1_000);
        assert_eq!(r_opt.new_state_hash, h_base);
        snapshots.push(deck.clone());
    }

    // Check every historical tx against baseline and snapshots
    let total_tx = opt_j.head_tx_id();
    for tx in 1..=total_tx {
        let d_opt = opt_j.checkout_tx(tx).unwrap();
        let d_base = base_j.checkout_tx(tx);
        assert_eq!(d_opt, d_base, "checkout_tx mismatch at tx {tx}");
    }
    assert_eq!(opt_j.replay_all().unwrap(), deck);

    // Full WAL round-trip
    let wal = opt_j.to_wal_bytes();
    let strict = CoWSlideJournal::replay_wal_strict(&wal).unwrap();
    assert_eq!(strict.head_state_hash(), opt_j.head_state_hash());
    assert_eq!(strict.replay_all().unwrap(), deck);
    for tx in [1, 15, 16, 17, 32, total_tx] {
        if tx <= total_tx {
            assert_eq!(strict.checkout_tx(tx).unwrap(), opt_j.checkout_tx(tx).unwrap());
        }
    }

    // Rollback across checkpoint boundaries + branch after rollback
    let target_rb = (total_tx / 2).max(1);
    let expected_rb = opt_j.checkout_tx(target_rb).unwrap();
    let mut rb_deck = opt_j.rollback_to(target_rb).unwrap();
    assert_eq!(rb_deck, expected_rb);
    assert_eq!(opt_j.head_tx_id(), target_rb);

    rb_deck.slides[0].title = String::from("Branched After Rollback");
    let r_branch = opt_j.commit_deck(&rb_deck, 999_000).unwrap();
    assert_eq!(r_branch.tx_id, target_rb + 1);
    assert_eq!(opt_j.replay_all().unwrap(), rb_deck);
    assert_eq!(opt_j.checkout_tx(1).unwrap(), snapshots[0]);

    // Compaction preserves exact head state & prunes blobs
    let pre_hash = opt_j.head_state_hash();
    let compact_r = opt_j.compact(1_000_000).unwrap();
    assert_eq!(compact_r.tx_id, 1);
    assert_eq!(compact_r.new_state_hash, pre_hash);
    assert_eq!(opt_j.replay_all().unwrap(), rb_deck);
    let compacted_wal = opt_j.to_wal_bytes();
    let replayed_compact = CoWSlideJournal::replay_wal_strict(&compacted_wal).unwrap();
    assert_eq!(replayed_compact.replay_all().unwrap(), rb_deck);
}

#[test]
fn test_keynote_iwa_and_apxl_exact_parity_against_baseline() {
    let key_bytes = build_synthetic_keynote_bundle(16);
    let (base_deck, base_stats) =
        baseline::import_keynote_with_stats(&key_bytes).expect("baseline keynote import");
    let (opt_deck, opt_stats) =
        import_keynote_with_stats(&key_bytes).expect("optimized keynote import");

    assert_eq!(opt_stats, base_stats);
    assert_eq!(opt_deck, base_deck);
    assert_eq!(opt_deck.metadata.title, "Keynote & Moonshot Deck");
    assert_eq!(opt_deck.metadata.author, "Burlesque Engineer");
    assert_eq!(opt_stats.slide_count, 16);
    assert_eq!(opt_stats.extracted_images, 4);

    // Overflow embedded images (> text slide count) append blank image slides identically to baseline
    let overflow_key = build_synthetic_keynote_bundle(3);
    let (base_ov_deck, base_ov_stats) =
        baseline::import_keynote_with_stats(&overflow_key).expect("baseline overflow keynote");
    let (opt_ov_deck, opt_ov_stats) =
        import_keynote_with_stats(&overflow_key).expect("optimized overflow keynote");
    assert_eq!(opt_ov_stats, base_ov_stats);
    assert_eq!(opt_ov_deck, base_ov_deck);
    assert_eq!(opt_ov_stats.text_slides, 3);
    assert_eq!(opt_ov_stats.extracted_images, 4);
    assert_eq!(opt_ov_deck.slide_count(), 4);

    // Legacy iWork '09 index.apxl.gz bundle
    let apxl = r#"<?xml version="1.0" encoding="UTF-8"?>
<key:presentation xmlns:key="http://developer.apple.com/namespaces/keynote2">
  <key:slide title="Fallback Title">
    <p>APXL Slide One &amp; Intro</p>
    <p>- First bullet</p>
    <notes>Direct note<p>Paragraph note</p></notes>
    <image href="./Data/photo.png"/>
  </key:slide>
  <key:slide name="Named Slide Only"/>
</key:presentation>"#;

    let mut gz = vec![0x1F, 0x8B, 0x08, 0x00, 0, 0, 0, 0, 0, 0xFF];
    let deflated = miniz_oxide::deflate::compress_to_vec(apxl.as_bytes(), 6);
    gz.extend_from_slice(&deflated);
    gz.extend_from_slice(&crc32fast::hash(apxl.as_bytes()).to_le_bytes());
    gz.extend_from_slice(&(apxl.len() as u32).to_le_bytes());

    let mut b = sex_archive::ArchiveBuilder::new(sex_archive::OutputFormat::Zip);
    b.add_file("index.apxl.gz", gz.len() as u64, 0, sex_archive::VecReader::new(gz))
        .unwrap();
    let png = make_valid_png();
    b.add_file("Data/photo.png", png.len() as u64, 0, sex_archive::VecReader::new(png))
        .unwrap();
    let mut apxl_zip = Vec::new();
    b.write(&mut apxl_zip, &mut sex_archive::no_progress).unwrap();

    let (apxl_deck, apxl_stats) = import_keynote_with_stats(&apxl_zip).unwrap();
    assert_eq!(apxl_stats.slide_count, 2);
    assert_eq!(apxl_deck.slides[0].title, "APXL Slide One & Intro");
    assert_eq!(apxl_deck.slides[0].notes(), "Direct note\nParagraph note");
    assert_eq!(apxl_deck.slides[1].title, "Named Slide Only");
}

// ============================================================================
// 2. Edge-Case & Adversarial Tests
// ============================================================================

#[test]
fn test_adversarial_pptx_keynote_and_journal_edge_cases() {
    // 1. Corrupt & truncated PPTX / Keynote inputs
    assert!(import_pptx(b"").is_err());
    assert!(import_pptx(b"not a zip").is_err());
    assert!(import_pptx(b"PK\x03\x04\x14\x00\x00\x00").is_err());
    assert!(import_keynote(b"").is_err());
    assert!(import_keynote(b"not a keynote archive").is_err());

    // PPTX with corrupt CRC32 on ppt/presentation.xml's ZIP member payload must fail cleanly
    let valid_pptx = export_pptx(&build_rich_pptx_deck(1)).unwrap();
    let mut bad_pres = valid_pptx.clone();
    let lfh_pos = bad_pres
        .windows(50)
        .position(|w| &w[0..4] == b"PK\x03\x04" && &w[30..50] == b"ppt/presentation.xml")
        .expect("ppt/presentation.xml local file header must exist");
    let data_idx = lfh_pos + 55;
    assert!(data_idx < bad_pres.len());
    bad_pres[data_idx] ^= 0x55;
    assert!(import_pptx(&bad_pres).is_err());

    // Empty deck export -> import creates fallback slide cleanly
    let empty_deck = Deck::new(AspectRatio::Ratio16x9);
    let empty_pptx = export_pptx(&empty_deck).unwrap();
    let reopened = import_pptx(&empty_pptx).unwrap();
    assert_eq!(reopened.slide_count(), 1);

    // parse_hex_color UTF-8 safety
    assert_eq!(parse_hex_color("日本"), None);
    assert_eq!(parse_hex_color("🚀"), None);
    assert_eq!(parse_hex_color("#AABBCC"), Some(Color::rgb(0xAA, 0xBB, 0xCC)));
    assert_eq!(parse_hex_color("80112233"), Some(Color::rgba(0x11, 0x22, 0x33, 0x80)));

    // Non-Keynote ZIP (e.g. a PPTX) must be rejected by import_keynote
    assert_eq!(import_keynote(&valid_pptx).unwrap_err(), Error::InvalidFormat);

    // Keynote with corrupt/truncated gzip (unterminated FNAME) must not panic
    let mut bad_gz_key = sex_archive::ArchiveBuilder::new(sex_archive::OutputFormat::Zip);
    let bad_gz = vec![0x1F, 0x8B, 0x08, 0x08, 0, 0, 0, 0, 0, 0, b'a', b'b', b'c', b'd', b'e', b'f', b'g', b'h'];
    bad_gz_key
        .add_file("index.apxl.gz", bad_gz.len() as u64, 0, sex_archive::VecReader::new(bad_gz))
        .unwrap();
    let mut bad_gz_zip = Vec::new();
    bad_gz_key.write(&mut bad_gz_zip, &mut sex_archive::no_progress).unwrap();
    let fallback_deck = import_keynote(&bad_gz_zip).unwrap();
    assert_eq!(fallback_deck.slide_count(), 1);

    // CoWSlideJournal duplicate slide ID rejection must be atomic (leave prior state intact)
    let mut deck = build_rich_journal_deck(3, false);
    let mut j = CoWSlideJournal::from_deck(&deck, 100).unwrap();
    let hash_before = j.head_state_hash();
    let mut dup_deck = deck.clone();
    dup_deck.slides[1].id = dup_deck.slides[0].id;
    assert_eq!(j.commit_deck(&dup_deck, 200).unwrap_err(), JournalError::CorruptRecord);
    assert_eq!(j.head_tx_id(), 1);
    assert_eq!(j.head_state_hash(), hash_before);
    assert_eq!(j.replay_all().unwrap(), deck);

    // Empty journal errors
    let mut empty_j = CoWSlideJournal::new();
    assert_eq!(empty_j.replay_all().unwrap_err(), JournalError::EmptyJournal);
    assert_eq!(empty_j.checkout_tx(1).unwrap_err(), JournalError::EmptyJournal);
    assert_eq!(empty_j.rollback_to(1).unwrap_err(), JournalError::EmptyJournal);
    assert_eq!(empty_j.compact(1).unwrap_err(), JournalError::EmptyJournal);

    // Corrupt binary slide / header records rejected
    assert_eq!(decode_slide(&[]).unwrap_err(), JournalError::CorruptRecord);
    assert_eq!(decode_slide(&[0u8; 12]).unwrap_err(), JournalError::CorruptRecord);
    assert_eq!(decode_deck_header(&[0xFF; 8]).unwrap_err(), JournalError::CorruptRecord);

    // Torn-tail WAL recovery & mid-log corruption rejection
    deck.slides[0].title = String::from("Tx 2");
    j.commit_deck(&deck, 200).unwrap();
    deck.slides[1].title = String::from("Tx 3");
    j.commit_deck(&deck, 300).unwrap();
    let wal = j.to_wal_bytes();
    let (rec, rep) = CoWSlideJournal::recover_from_wal(&wal[..wal.len() - 7]).unwrap();
    assert!(rep.torn_tail_discarded);
    assert_eq!(rep.recovered_tx_id, 2);
    assert_eq!(rec.head_tx_id(), 2);

    // Trailing sentinel mismatch on full-length WAL
    let mut bad_sentinel = wal.clone();
    let last = bad_sentinel.len() - 1;
    bad_sentinel[last] ^= 0xFF;
    assert!(CoWSlideJournal::replay_wal_strict(&bad_sentinel).is_err());
    let (rec2, rep2) = CoWSlideJournal::recover_from_wal(&bad_sentinel).unwrap();
    assert!(rep2.torn_tail_discarded);
    assert_eq!(rec2.head_tx_id(), 2);
    // Chart -0.0f64 vs +0.0f64 bit-exactness in CoWSlideJournal (PartialEq treats them equal
    // while encode_chart_data writes f64::to_bits(), so commit_deck must NOT skip the change!).
    let mut chart_deck = Deck::new(AspectRatio::Ratio16x9);
    {
        let s = chart_deck.add_slide(SlideLayout::Blank);
        let ch = ChartElement::new(
            Rect::new(100.0, 100.0, 500.0, 300.0),
            ChartKind::Bar,
            vec!["A".into()],
            vec![ChartSeries::new("S", vec![0.0_f64])],
        );
        s.add_element(SlideElement::Chart(ch));
    }
    let mut cj = CoWSlideJournal::from_deck(&chart_deck, 10).unwrap();
    if let SlideElement::Chart(ref mut ch) = chart_deck.slides[0].elements[0] {
        ch.data.series[0].values[0] = -0.0_f64;
    }
    let r_neg_zero = cj.commit_deck(&chart_deck, 20).unwrap();
    assert!(!r_neg_zero.skipped_noop, "-0.0f64 has distinct wire bits from +0.0f64");
    assert_eq!(r_neg_zero.new_state_hash, CoWSlideJournal::hash_deck(&chart_deck));

    let _ = (WAL_MAGIC, WAL_VERSION, WAL_FRAME_MAGIC, WAL_COMMIT_SENTINEL);
}

// ============================================================================
// 3. Paired `--release` Wall-Clock Microbenchmarks (Baseline vs Optimized)
// ============================================================================

fn median_us<F: FnMut()>(trials: usize, iters_per_trial: usize, mut f: F) -> f64 {
    // Warmup
    f();
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        for _ in 0..iters_per_trial {
            f();
        }
        let dt: Duration = t0.elapsed();
        samples.push(dt.as_secs_f64() * 1_000_000.0 / iters_per_trial as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

#[test]
fn bench_office_and_cow_journal_release() {
    if cfg!(debug_assertions) {
        // Keep debug CI fast while still exercising all benchmark harnesses once with baseline parity.
        let deck = build_rich_pptx_deck(3);
        let z = export_pptx(&deck).unwrap();
        let opt_pptx = import_pptx(&z).unwrap();
        assert_eq!(opt_pptx, baseline::import_pptx(&z).unwrap());
        assert_eq!(opt_pptx.slide_count(), 3);
        let jdeck = build_rich_journal_deck(4, false);
        let j = CoWSlideJournal::from_deck(&jdeck, 1).unwrap();
        assert_eq!(j.replay_all().unwrap(), jdeck);
        let kbytes = build_synthetic_keynote_bundle(3);
        let (base_kdeck, base_kstats) = baseline::import_keynote_with_stats(&kbytes).unwrap();
        let (opt_kdeck, opt_kstats) = import_keynote_with_stats(&kbytes).unwrap();
        assert_eq!(opt_kstats, base_kstats);
        assert_eq!(opt_kdeck, base_kdeck);
        // 3 IWA text slides + 1 overflow image slide from the 4 Data/photo-*.png entries
        assert_eq!(opt_kstats.text_slides, 3);
        assert_eq!(opt_kstats.extracted_images, 4);
        assert_eq!(opt_kdeck.slide_count(), 4);
        return;
    }

    let trials = 7;

    // 1. PPTX Export (40-slide rich deck)
    let pptx_deck = build_rich_pptx_deck(40);
    let base_export_us = median_us(trials, 2, || {
        let out = baseline::export_pptx(black_box(&pptx_deck)).unwrap();
        black_box(out.len());
    });
    let opt_export_us = median_us(trials, 5, || {
        let out = export_pptx(black_box(&pptx_deck)).unwrap();
        black_box(out.len());
    });

    // 2. PPTX Import (40-slide rich deck exported by baseline so identical input bytes!)
    let pptx_bytes = baseline::export_pptx(&pptx_deck).unwrap();
    let base_import_us = median_us(trials, 3, || {
        let d = baseline::import_pptx(black_box(&pptx_bytes)).unwrap();
        black_box(d.slides.len());
    });
    let opt_import_us = median_us(trials, 10, || {
        let d = import_pptx(black_box(&pptx_bytes)).unwrap();
        black_box(d.slides.len());
    });

    // 3. CoW Journal: 1-slide edit commit on an 80-slide rich deck (with decoded images)
    let mut jdeck_base = build_rich_journal_deck(80, true);
    let mut jdeck_opt = jdeck_base.clone();
    let mut base_journal = baseline::BaselineJournal::new();
    base_journal.commit_deck(&jdeck_base, 1);
    let mut opt_journal = CoWSlideJournal::from_deck(&jdeck_opt, 1).unwrap();
    let mut seq_b = 2u64;
    let base_commit_us = median_us(trials, 3, || {
        jdeck_base.slides[40].title = format!("Edit {seq_b}");
        let h = base_journal.commit_deck(black_box(&jdeck_base), seq_b * 100);
        seq_b += 1;
        black_box(h);
    });
    let mut seq_o = 2u64;
    let opt_commit_us = median_us(trials, 5, || {
        jdeck_opt.slides[40].title = format!("Edit {seq_o}");
        let r = opt_journal
            .commit_deck(black_box(&jdeck_opt), seq_o * 100)
            .unwrap();
        seq_o += 1;
        black_box(r);
    });

    // 4. CoW Journal: checkout_tx across 120-commit history on a 40-slide deck
    let mut hdeck = build_rich_journal_deck(40, false);
    let mut base_hist = baseline::BaselineJournal::new();
    base_hist.commit_deck(&hdeck, 1);
    let mut opt_hist = CoWSlideJournal::from_deck(&hdeck, 1).unwrap();
    for tx in 2..=120u64 {
        let idx = (tx as usize) % hdeck.slides.len();
        hdeck.slides[idx].title = format!("History tx {tx}");
        base_hist.commit_deck(&hdeck, tx * 100);
        opt_hist.commit_deck(&hdeck, tx * 100).unwrap();
    }
    let base_checkout_us = median_us(trials, 3, || {
        let d = base_hist.checkout_tx(black_box(115));
        black_box(d.slides.len());
    });
    let opt_checkout_us = median_us(trials, 20, || {
        let d = opt_hist.checkout_tx(black_box(115)).unwrap();
        black_box(d.slides.len());
    });

    // 5. Keynote IWA/Snappy/Protobuf Import (32-slide synthetic .key bundle)
    let key_bytes = build_synthetic_keynote_bundle(32);
    let base_key_us = median_us(trials, 3, || {
        let (d, s) = baseline::import_keynote_with_stats(black_box(&key_bytes)).unwrap();
        black_box((d.slides.len(), s.slide_count));
    });
    let opt_key_us = median_us(trials, 10, || {
        let (d, s) = import_keynote_with_stats(black_box(&key_bytes)).unwrap();
        black_box((d.slides.len(), s.slide_count));
    });

    eprintln!("=== OFFICE & COW JOURNAL BENCHMARKS (--release, median us) ===");
    eprintln!(
        "pptx_export_40slides      : baseline={:9.1} us | opt={:9.1} us | speedup={:6.2}x",
        base_export_us,
        opt_export_us,
        base_export_us / opt_export_us.max(0.001)
    );
    eprintln!(
        "pptx_import_40slides      : baseline={:9.1} us | opt={:9.1} us | speedup={:6.2}x",
        base_import_us,
        opt_import_us,
        base_import_us / opt_import_us.max(0.001)
    );
    eprintln!(
        "cow_commit_1of80_slides   : baseline={:9.1} us | opt={:9.1} us | speedup={:6.2}x",
        base_commit_us,
        opt_commit_us,
        base_commit_us / opt_commit_us.max(0.001)
    );
    eprintln!(
        "cow_checkout_tx115_of_120 : baseline={:9.1} us | opt={:9.1} us | speedup={:6.2}x",
        base_checkout_us,
        opt_checkout_us,
        base_checkout_us / opt_checkout_us.max(0.001)
    );
    eprintln!(
        "keynote_import_32slides   : baseline={:9.1} us | opt={:9.1} us | speedup={:6.2}x",
        base_key_us,
        opt_key_us,
        base_key_us / opt_key_us.max(0.001)
    );
}
