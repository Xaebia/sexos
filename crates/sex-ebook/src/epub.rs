// SPDX-License-Identifier: GPL-3.0-only
//! EPUB 2 and 3: container, OPF package and table of contents.
use crate::zip::{StrIndex, Zip};
use crate::{folder, resolve, Book, Chapter, Error, Format, TocEntry, BOOK_MAX, MEMBER_MAX, SPINE_MAX};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use sex_xml::{html, parse, text_of, Node};

struct Item { id: String, href: String, media: String, properties: String }

fn read_text(z: &Zip, path: &str) -> Result<String, Error> { Ok(text_of(&z.read(path, MEMBER_MAX)?)) }

fn decode_href(s: &str) -> String {
    if !s.contains('%') {
        return String::from(s);
    }
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |c: u8| (c as char).to_digit(16);
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Validates and resolves an archive-relative EPUB path, rejecting leading `/` and `..` traversal.
fn safe_rel_path(base: &str, raw_href: &str) -> Result<String, Error> {
    let raw = raw_href.split('#').next().unwrap_or("");
    let decoded = decode_href(raw);
    let unsafe_segment = |s: &str| {
        s.is_empty()
            || s.starts_with('/')
            || s.contains('\\')
            || s.contains('\0')
            || s.split('/').any(|p| p == "..")
    };
    if unsafe_segment(raw) || unsafe_segment(&decoded) {
        return Err(Error::NotBook("unsafe path in EPUB archive"));
    }
    let resolved = resolve(base, raw_href);
    if resolved.is_empty() {
        return Err(Error::NotBook("empty path in EPUB archive"));
    }
    Ok(resolved)
}

/// Resolves a TOC link relative to `nav`/`ncx` without allowing leading `/` or root escape.
fn safe_toc_path(base: &str, raw_href: &str) -> Option<String> {
    let raw = raw_href.split('#').next().unwrap_or("");
    let decoded = decode_href(raw);
    let bad = |s: &str| s.is_empty() || s.starts_with('/') || s.contains('\\') || s.contains('\0');
    if bad(raw) || bad(&decoded) {
        return None;
    }
    let mut depth = base.split('/').filter(|p| !p.is_empty()).count();
    for seg in decoded.split('/') {
        match seg {
            "" | "." => {}
            ".." => depth = depth.checked_sub(1)?,
            _ => depth += 1,
        }
    }
    let resolved = resolve(base, raw_href);
    (!resolved.is_empty()).then_some(resolved)
}

pub fn read(z: &Zip) -> Result<Book, Error> {
    let container = parse(&read_text(z, "META-INF/container.xml")?);
    let opf_path = match container.find("rootfile").and_then(|r| r.attr("full-path")) {
        Some(path) => safe_rel_path("", path)?,
        None => z
            .entries
            .iter()
            .find(|e| e.name.ends_with(".opf"))
            .map(|e| safe_rel_path("", &e.name))
            .transpose()?
            .ok_or(Error::NotBook("the EPUB names no package document"))?,
    };
    let opf = parse(&read_text(z, &opf_path)?);
    let base = folder(&opf_path);
    let package = opf.child("package").ok_or(Error::NotBook("the package document has no package element"))?;
    let meta = package.child("metadata");
    let title = meta.and_then(|m| m.find("title")).map(Node::text_trim).unwrap_or_default();
    let author = meta.and_then(|m| m.find("creator")).map(Node::text_trim).unwrap_or_default();

    let mut items = Vec::new();
    if let Some(manifest) = package.child("manifest") {
        for it in manifest.children_named("item") {
            let raw_href = it.attr("href").ok_or(Error::NotBook("manifest item has no href"))?;
            items.push(Item {
                id: String::from(it.attr("id").unwrap_or("")),
                href: safe_rel_path(base, raw_href)?,
                media: String::from(it.attr("media-type").unwrap_or("")),
                properties: String::from(it.attr("properties").unwrap_or("")),
            });
        }
    }
    let item_by_id = StrIndex::build(items.len(), false, |i| &items[i].id);
    let spine_node = package.child("spine");
    // Each manifest item enters the spine once: a repeated itemref would unpack the same
    // chapter again and again (issue #302), and readers show it once anyway.
    let mut spine: Vec<usize> = Vec::new();
    let mut seen = vec![false; items.len()];
    if let Some(s) = spine_node {
        for r in s.children_named("itemref") {
            if spine.len() >= SPINE_MAX { break; }
            let Some(id) = r.attr("idref") else { continue };
            let Some(idx) = item_by_id.get(id, false, |i| &items[i].id) else { continue };
            if !seen[idx] {
                seen[idx] = true;
                spine.push(idx);
            }
        }
    }
    if spine.is_empty() { return Err(Error::NotBook("the EPUB's spine is empty")); }

    let mut chapters = Vec::with_capacity(spine.len());
    let mut budget = BOOK_MAX;
    for &idx in &spine {
        let bytes = z.read(&items[idx].href, MEMBER_MAX.min(budget))?;
        budget = budget.saturating_sub(bytes.len());
        let blocks = html::blocks(&text_of(&bytes));
        chapters.push(Chapter { title: String::new(), blocks });
    }
    let chapter_by_href = StrIndex::build(spine.len(), false, |i| &items[spine[i]].href);
    let chapter_of = |path: &str| chapter_by_href.get(path, false, |i| &items[spine[i]].href);

    // The EPUB 3 navigation document, else the NCX (spine's toc, or any NCX item).
    let mut toc = Vec::new();
    if let Some(nav) = items.iter().find(|i| i.properties.split_ascii_whitespace().any(|p| p == "nav")) {
        match read_text(z, &nav.href) {
            Ok(text) => nav_toc(&parse(&text), folder(&nav.href), &chapter_of, &mut toc),
            Err(Error::Zip(crate::zip::Error::Missing)) => {}
            Err(e) => return Err(e),
        }
    }
    if toc.is_empty() {
        let ncx = spine_node
            .and_then(|s| s.attr("toc"))
            .and_then(|id| item_by_id.get(id, false, |i| &items[i].id))
            .map(|idx| &items[idx])
            .or_else(|| items.iter().find(|i| i.media == "application/x-dtbncx+xml"));
        if let Some(ncx) = ncx {
            match read_text(z, &ncx.href) {
                Ok(text) => {
                    let doc = parse(&text);
                    if let Some(map) = doc.find("navMap") { ncx_points(map, folder(&ncx.href), 0, &chapter_of, &mut toc); }
                }
                Err(Error::Zip(crate::zip::Error::Missing)) => {}
                Err(e) => return Err(e),
            }
        }
    }
    // Chapter titles: the first TOC entry for it, else its first heading.
    let mut first_toc = vec![None; chapters.len()];
    for (ti, t) in toc.iter().enumerate() {
        if let Some(slot) = first_toc.get_mut(t.chapter) {
            if slot.is_none() {
                *slot = Some(ti);
            }
        }
    }
    for (n, c) in chapters.iter_mut().enumerate() {
        c.title = first_toc[n]
            .map(|ti| toc[ti].label.clone())
            .or_else(|| c.blocks.iter().find(|b| matches!(b.kind, html::Kind::Heading(_))).map(|b| b.text.clone()))
            .unwrap_or_else(|| format!("Part {}", n + 1));
    }
    if toc.is_empty() {
        toc = chapters.iter().enumerate().filter(|(_, c)| !c.blocks.is_empty()).map(|(n, c)| TocEntry { label: c.title.clone(), chapter: n, depth: 0 }).collect();
    }
    Ok(Book { format: Format::Epub, title, author, chapters, toc, images: Vec::new() })
}

fn nav_toc(doc: &Node, base: &str, chapter_of: &dyn Fn(&str) -> Option<usize>, toc: &mut Vec<TocEntry>) {
    let mut navs = Vec::new();
    doc.find_all("nav", &mut navs);
    let Some(nav) = navs.iter().find(|n| n.attr("epub:type").is_some_and(|t| t.split(' ').any(|w| w == "toc"))).or(navs.first()) else { return };
    if let Some(ol) = nav.find("ol") { nav_list(ol, base, 0, chapter_of, toc); }
}

fn nav_list(ol: &Node, base: &str, depth: u8, chapter_of: &dyn Fn(&str) -> Option<usize>, toc: &mut Vec<TocEntry>) {
    for li in ol.children_named("li") {
        let link = li.child("a").or_else(|| li.child("span"));
        if let Some(a) = link {
            let label = a.text_trim();
            if let Some(chapter) = a.attr("href").and_then(|h| safe_toc_path(base, h)).and_then(|p| chapter_of(&p)) {
                if !label.is_empty() { toc.push(TocEntry { label, chapter, depth }); }
            }
        }
        if let Some(sub) = li.child("ol") { nav_list(sub, base, depth.saturating_add(1), chapter_of, toc); }
    }
}

fn ncx_points(parent: &Node, base: &str, depth: u8, chapter_of: &dyn Fn(&str) -> Option<usize>, toc: &mut Vec<TocEntry>) {
    for p in parent.children_named("navPoint") {
        let label = p.child("navLabel").map(Node::text_trim).unwrap_or_default();
        if let Some(chapter) = p.child("content").and_then(|c| c.attr("src")).and_then(|s| safe_toc_path(base, s)).and_then(|p| chapter_of(&p)) {
            if !label.is_empty() { toc.push(TocEntry { label, chapter, depth }); }
        }
        ncx_points(p, base, depth.saturating_add(1), chapter_of, toc);
    }
}
