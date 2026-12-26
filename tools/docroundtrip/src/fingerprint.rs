// SPDX-License-Identifier: GPL-3.0-only
//! What a docx, xlsx or pptx file holds, read straight from its XML (not through our
//! engines), as "facts" in categories: paragraph texts, bold runs, table shapes, cell
//! values and formulas, column widths, slide shape positions and so on. Comparing the
//! facts of a file before and after our apps save it shows what a round trip lost.
//!
//! Facts are a multiset per category; ids that a writer may renumber (relationship ids,
//! numbering ids, style ids' spelling) are left out or normalised.
use std::collections::BTreeMap;
use std::io::{Cursor, Read};

pub type Facts = BTreeMap<&'static str, Vec<String>>;

const W: &str = "http://schemas.openxmlformats.org/wordprocessingml/2006/main";
const A: &str = "http://schemas.openxmlformats.org/drawingml/2006/main";
const S: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const P: &str = "http://schemas.openxmlformats.org/presentationml/2006/main";
const R: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const C: &str = "http://schemas.openxmlformats.org/drawingml/2006/chart";

pub struct Package { files: BTreeMap<String, Vec<u8>> }

impl Package {
    pub fn read(bytes: &[u8]) -> Result<Package, String> {
        let mut z = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| format!("not a zip: {e}"))?;
        let mut files = BTreeMap::new();
        for i in 0..z.len() {
            let mut f = z.by_index(i).map_err(|e| e.to_string())?;
            if f.is_dir() { continue; }
            let mut v = Vec::new();
            f.read_to_end(&mut v).map_err(|e| e.to_string())?;
            files.insert(f.name().trim_start_matches('/').to_string(), v);
        }
        Ok(Package { files })
    }
    fn text(&self, name: &str) -> Option<String> {
        self.files.get(name).map(|b| String::from_utf8_lossy(b).trim_start_matches('\u{feff}').to_string())
    }
    fn names(&self, prefix: &str, suffix: &str) -> Vec<String> {
        self.files.keys().filter(|k| k.starts_with(prefix) && k.ends_with(suffix)).cloned().collect()
    }
    /// Relationship targets of `part` (id -> full part name).
    fn rels(&self, part: &str) -> BTreeMap<String, String> {
        let (dir, file) = part.rsplit_once('/').unwrap_or(("", part));
        let rels = if dir.is_empty() { format!("_rels/{file}.rels") } else { format!("{dir}/_rels/{file}.rels") };
        let mut out = BTreeMap::new();
        let Some(x) = self.text(&rels) else { return out };
        let Ok(d) = roxmltree::Document::parse(&x) else { return out };
        for n in d.descendants().filter(|n| n.has_tag_name("Relationship")) {
            let (Some(id), Some(t)) = (n.attribute("Id"), n.attribute("Target")) else { continue };
            if n.attribute("TargetMode") == Some("External") { continue; }
            out.insert(id.to_string(), resolve(dir, t));
        }
        out
    }
}

fn resolve(dir: &str, target: &str) -> String {
    if let Some(t) = target.strip_prefix('/') { return t.to_string(); }
    let mut parts: Vec<&str> = if dir.is_empty() { Vec::new() } else { dir.split('/').collect() };
    for seg in target.split('/') {
        match seg { ".." => { parts.pop(); } "." | "" => {} s => parts.push(s) }
    }
    parts.join("/")
}

fn parse(x: &str) -> Option<roxmltree::Document<'_>> {
    roxmltree::Document::parse_with_options(x, roxmltree::ParsingOptions { allow_dtd: false, nodes_limit: 50_000_000, ..Default::default() }).ok()
}

fn is(n: &roxmltree::Node, ns: &str, name: &str) -> bool { n.is_element() && n.tag_name().name() == name && n.tag_name().namespace() == Some(ns) }
fn wattr<'a>(n: &roxmltree::Node<'a, 'a>, ns: &str, name: &str) -> Option<&'a str> { n.attribute((ns, name)) }
fn child<'a>(n: &roxmltree::Node<'a, 'a>, ns: &str, name: &str) -> Option<roxmltree::Node<'a, 'a>> { n.children().find(|c| is(c, ns, name)) }
fn snip(s: &str) -> String { s.chars().take(24).collect::<String>().trim().to_string() }
fn norm_space(s: &str) -> String { s.split_whitespace().collect::<Vec<_>>().join(" ") }
fn push(f: &mut Facts, k: &'static str, v: String) { f.entry(k).or_default().push(v); }

/// A chart part's content: the kind of each plot, its series names, categories and
/// numbers (the cached values Office shows before it opens the workbook).
fn chart_facts(pkg: &Package, part: &str, owner: &str, f: &mut Facts) {
    push(f, "charts", format!("{owner} chart"));
    let Some(x) = pkg.text(part) else { return };
    let Some(d) = parse(&x) else { return };
    let Some(plot) = d.descendants().find(|n| is(n, C, "plotArea")) else { return };
    for (pi, kind) in plot.children().filter(|n| n.is_element() && n.tag_name().namespace() == Some(C) && n.tag_name().name().ends_with("Chart")).enumerate() {
        let k = kind.tag_name().name();
        let dir = kind.children().find(|n| is(n, C, "barDir")).and_then(|n| n.attribute("val")).unwrap_or("");
        push(f, "chart data", format!("{owner} plot {pi} {k} {dir}"));
        for (si, ser) in kind.children().filter(|n| is(n, C, "ser")).enumerate() {
            let pts = |name: &str| -> Vec<String> {
                ser.children().find(|n| is(n, C, name)).map(|n| n.descendants().filter(|p| is(p, C, "pt")).map(|p| {
                    let v = p.children().find(|v| is(v, C, "v")).and_then(|v| v.text()).unwrap_or("").trim().to_string();
                    let v = v.parse::<f64>().map(|x| format!("{x:.6}")).unwrap_or(v);
                    format!("{}={v}", p.attribute("idx").unwrap_or("?"))
                }).collect()).unwrap_or_default()
            };
            let tx = ser.children().find(|n| is(n, C, "tx")).map(|t| t.descendants().filter(|v| is(v, C, "v")).filter_map(|v| v.text()).collect::<String>()).unwrap_or_default();
            push(f, "chart data", format!("{owner} plot {pi} series {si} name {}", snip(&tx)));
            for v in pts("val").into_iter().chain(pts("yVal")) { push(f, "chart data", format!("{owner} plot {pi} series {si} value {v}")); }
            for v in pts("xVal") { push(f, "chart data", format!("{owner} plot {pi} series {si} x {v}")); }
            if si == 0 { for v in pts("cat") { push(f, "chart data", format!("{owner} plot {pi} category {v}")); } }
        }
    }
}
/// "On" unless val is 0/false/off.
fn on(n: &roxmltree::Node) -> bool { !matches!(wattr(n, W, "val"), Some("0" | "false" | "off" | "none")) }

// ---------------------------------------------------------------- Word

pub fn docx(pkg: &Package) -> Result<Facts, String> {
    let main = pkg.text("word/document.xml").ok_or("no word/document.xml")?;
    let d = parse(&main).ok_or("bad document.xml")?;
    let mut f = Facts::new();
    word_story(&d, &mut f, "");
    for sect in d.descendants().filter(|n| is(n, W, "sectPr")) {
        if let Some(s) = child(&sect, W, "pgSz") {
            push(&mut f, "page", format!("size {}x{} {}", wattr(&s, W, "w").unwrap_or("?"), wattr(&s, W, "h").unwrap_or("?"), wattr(&s, W, "orient").unwrap_or("portrait")));
        }
        if let Some(m) = child(&sect, W, "pgMar") {
            push(&mut f, "page", format!("margins {} {} {} {}", wattr(&m, W, "top").unwrap_or("?"), wattr(&m, W, "right").unwrap_or("?"), wattr(&m, W, "bottom").unwrap_or("?"), wattr(&m, W, "left").unwrap_or("?")));
        }
        if let Some(c) = child(&sect, W, "cols") { if let Some(n) = wattr(&c, W, "num") { if n != "1" { push(&mut f, "page", format!("columns {n}")); } } }
    }
    for part in pkg.names("word/header", ".xml").into_iter().chain(pkg.names("word/footer", ".xml")) {
        let Some(x) = pkg.text(&part) else { continue };
        let Some(h) = parse(&x) else { continue };
        let kind = if part.contains("header") { "header" } else { "footer" };
        let mut hf = Facts::new();
        word_story(&h, &mut hf, kind);
        for t in hf.remove("text").unwrap_or_default() { push(&mut f, "headers", format!("{kind}: {t}")); }
        for t in hf.remove("fields").unwrap_or_default() { push(&mut f, "fields", format!("{kind}: {t}")); }
    }
    let rels = pkg.rels("word/document.xml");
    for n in d.descendants().filter(|n| is(n, W, "hyperlink")) {
        let target = n.attribute((R, "id")).and_then(|id| rels.get(id).cloned()).or(wattr(&n, W, "anchor").map(|a| format!("#{a}")));
        let text: String = n.descendants().filter(|t| is(t, W, "t")).filter_map(|t| t.text()).collect();
        // External link targets are not in `rels` (TargetMode External): note the text.
        push(&mut f, "links", format!("{} -> {}", snip(&text), if target.is_some() { "internal" } else { "external" }));
    }
    // Also detect HYPERLINK complex fields (`w:fldChar` + `w:instrText HYPERLINK`) outside
    // `<w:hyperlink>` so a silently dropped hyperlink field is caught in `links`.
    for p in d.descendants().filter(|n| is(n, W, "p")) {
        let mut stack: Vec<(String, bool, String)> = Vec::new();
        for n in p.descendants() {
            if n.ancestors().any(|a| is(&a, W, "hyperlink")) { continue; }
            if is(&n, W, "fldChar") {
                match wattr(&n, W, "fldCharType") {
                    Some("begin") => stack.push((String::new(), false, String::new())),
                    Some("separate") => { if let Some(top) = stack.last_mut() { top.1 = true; } }
                    Some("end") => {
                        if let Some((instr, _, result)) = stack.pop() {
                            if instr.split_whitespace().next().is_some_and(|w| w.eq_ignore_ascii_case("HYPERLINK")) {
                                let kind = if instr.contains("\\l ") { "internal" } else { "external" };
                                push(&mut f, "links", format!("{} -> {kind}", snip(&result)));
                            }
                        }
                    }
                    _ => {}
                }
            } else if is(&n, W, "instrText") {
                if let Some((instr, false, _)) = stack.last_mut() {
                    if let Some(t) = n.text() { instr.push_str(t); }
                }
            } else if is(&n, W, "t") {
                if let Some((_, true, result)) = stack.last_mut() {
                    if let Some(t) = n.text() { result.push_str(t); }
                }
            }
        }
    }
    if let Some(sx) = pkg.text("word/settings.xml") {
        if let Some(sd) = parse(&sx) {
            if sd.descendants().any(|n| is(&n, W, "trackRevisions") && on(&n)) {
                push(&mut f, "revisions", String::from("trackRevisions=on"));
            }
        }
    }
    word_comments(pkg, &d, &rels, &mut f);
    Ok(f)
}

const W15: &str = "http://schemas.microsoft.com/office/word/2012/wordml";

/// True when `n` is a paragraph-mark revision wrapper (`w:pPr/w:rPr/w:ins` or `w:del`).
fn is_para_mark_rev(n: &roxmltree::Node) -> bool {
    n.parent().is_some_and(|p| is(&p, W, "rPr") && p.parent().is_some_and(|pp| is(&pp, W, "pPr")))
}

/// Collect text owned directly by a revision element without descending into nested revisions.
fn collect_rev_text(n: &roxmltree::Node, want_del: bool, out: &mut String, has_del_instr: &mut bool) {
    for c in n.children() {
        if !c.is_element() { continue; }
        if is(&c, W, "ins") || is(&c, W, "del") || is(&c, W, "moveTo") || is(&c, W, "moveFrom") {
            continue;
        }
        if want_del && is(&c, W, "delText") {
            if let Some(t) = c.text() { out.push_str(t); }
        } else if !want_del && is(&c, W, "t") {
            if let Some(t) = c.text() { out.push_str(t); }
        } else if is(&c, W, "tab") {
            out.push('\t');
        } else if is(&c, W, "delInstrText") {
            if !c.text().is_some_and(|t| t.split_whitespace().next().is_some_and(|w| w.eq_ignore_ascii_case("HYPERLINK"))) {
                *has_del_instr = true;
            }
        } else {
            collect_rev_text(&c, want_del, out, has_del_instr);
        }
    }
}

fn word_revisions(d: &roxmltree::Document, f: &mut Facts) {
    // Document-level structural property changes (outside paragraphs).
    for n in d.descendants().filter(|n| n.is_element() && n.tag_name().namespace() == Some(W)) {
        for tag in ["tblPrChange", "trPrChange", "tcPrChange", "sectPrChange"] {
            if n.tag_name().name() == tag {
                let author = wattr(&n, W, "author").unwrap_or("").trim();
                let date = wattr(&n, W, "date").unwrap_or("").trim();
                if wattr(&n, W, "id").is_none_or(|v| v.trim().is_empty()) {
                    push(f, "revisions", format!("{tag} missing-id author={author}"));
                }
                push(f, "revisions", format!("{tag} author={author} date={date}"));
            }
        }
    }
    // Tracked revision spans inside paragraphs, coalescing adjacent spans with the same
    // (kind, author, date) because writers may split or merge runs inside w:ins / w:del.
    for p in d.descendants().filter(|n| is(n, W, "p")) {
        let mut merged: Vec<((&'static str, String, String), String)> = Vec::new();
        let mut prop_changes: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for n in p.descendants() {
            if !n.is_element() { continue; }
            let kind = match n.tag_name() {
                t if t.namespace() == Some(W) && t.name() == "ins" => Some(("ins", false)),
                t if t.namespace() == Some(W) && t.name() == "del" => Some(("del", true)),
                t if t.namespace() == Some(W) && t.name() == "moveTo" => Some(("moveTo", false)),
                t if t.namespace() == Some(W) && t.name() == "moveFrom" => Some(("moveFrom", true)),
                _ => None,
            };
            if let Some((k, want_del)) = kind {
                let author = wattr(&n, W, "author").unwrap_or("").trim().to_string();
                let date = wattr(&n, W, "date").unwrap_or("").trim().to_string();
                let id_ok = wattr(&n, W, "id").is_some_and(|v| !v.trim().is_empty());
                if !id_ok { push(f, "revisions", format!("{k} missing-id author={author}")); }
                if is_para_mark_rev(&n) {
                    push(f, "revisions", format!("{k}-mark author={author} date={date}"));
                    continue;
                }
                let mut text = String::new();
                let mut has_del_instr = false;
                collect_rev_text(&n, want_del, &mut text, &mut has_del_instr);
                if has_del_instr {
                    push(f, "revisions", format!("{k}-instr author={author} date={date}"));
                }
                if !text.trim().is_empty() {
                    let key = (k, author, date);
                    if let Some((_, last_text)) = merged.last_mut().filter(|(lk, _)| *lk == key) {
                        last_text.push_str(&text);
                    } else {
                        merged.push((key, text));
                    }
                }
                continue;
            }
            for tag in ["rPrChange", "pPrChange"] {
                if is(&n, W, tag) {
                    let author = wattr(&n, W, "author").unwrap_or("").trim();
                    let date = wattr(&n, W, "date").unwrap_or("").trim();
                    if wattr(&n, W, "id").is_none_or(|v| v.trim().is_empty()) {
                        push(f, "revisions", format!("{tag} missing-id author={author}"));
                    }
                    let label = if tag == "rPrChange" && is_para_mark_rev(&n) { "rPrChange-mark" } else { tag };
                    // Deduplicate identical (kind, author, date) within a paragraph because writers
                    // merge/split adjacent runs (e.g. HYPERLINK field runs) carrying the same change.
                    prop_changes.insert(format!("{label} author={author} date={date}"));
                }
            }
        }
        for pc in prop_changes {
            push(f, "revisions", pc);
        }
        for ((k, author, date), text) in merged {
            push(f, "revisions", format!("{k} author={author} date={date}: {}", snip(&norm_space(&text))));
        }
    }
}

fn word_comments(pkg: &Package, doc: &roxmltree::Document, rels: &BTreeMap<String, String>, f: &mut Facts) {
    let Some(cx) = pkg.text("word/comments.xml") else { return };
    let Some(cd) = parse(&cx) else {
        push(f, "comments", String::from("comments.xml unparseable"));
        return;
    };
    let rel_wired = rels.values().any(|t| t == "word/comments.xml");
    let ct_wired = pkg.text("[Content_Types].xml")
        .and_then(|x| parse(&x).map(|d| d.descendants().any(|n| n.has_tag_name("Override") && n.attribute("PartName") == Some("/word/comments.xml"))))
        .unwrap_or(false);
    if rel_wired && ct_wired {
        push(f, "comments", String::from("package: comments part wired"));
    }
    let mut by_id: BTreeMap<String, String> = BTreeMap::new();
    for c in cd.descendants().filter(|n| is(n, W, "comment")) {
        let id = wattr(&c, W, "id").unwrap_or("").to_string();
        let author = wattr(&c, W, "author").unwrap_or("").trim().to_string();
        let date = wattr(&c, W, "date").unwrap_or("").trim().to_string();
        let initials = wattr(&c, W, "initials").unwrap_or("").trim().to_string();
        let text: String = c.descendants().filter(|t| is(t, W, "t") || is(t, W, "tab")).map(|t| if is(&t, W, "tab") { "\t" } else { t.text().unwrap_or("") }).collect();
        let text = norm_space(&text);
        let key = format!("author={author} date={date} initials={initials}: {}", snip(&text));
        push(f, "comments", format!("comment {key}"));
        if !id.is_empty() { by_id.insert(id, key); }
    }
    // Check anchored range markers and references in the main document, matched via comment
    // metadata so sequential ID renumbering on save does not produce false diffs.
    for (tag, label) in [("commentRangeStart", "range-start"), ("commentRangeEnd", "range-end"), ("commentReference", "ref")] {
        for n in doc.descendants().filter(|n| is(n, W, tag)) {
            let id = wattr(&n, W, "id").unwrap_or("");
            if let Some(key) = by_id.get(id) {
                push(f, "comments", format!("{label} {key}"));
            }
        }
    }
    if let Some(ex) = pkg.text("word/commentsExtended.xml") {
        if let Some(ed) = parse(&ex) {
            let mut resolved = 0usize;
            let mut replies = 0usize;
            for n in ed.descendants().filter(|n| is(n, W15, "commentEx")) {
                if matches!(n.attribute((W15, "done")), Some("1" | "true")) { resolved += 1; }
                if n.attribute((W15, "paraIdParent")).is_some() { replies += 1; }
            }
            if resolved > 0 { push(f, "comments", format!("resolved={resolved}")); }
            if replies > 0 { push(f, "comments", format!("replies={replies}")); }
        }
    }
}

fn word_story(d: &roxmltree::Document, f: &mut Facts, _kind: &str) {
    word_revisions(d, f);
    for p in d.descendants().filter(|n| is(n, W, "p")) {
        let text: String = p.descendants().filter(|t| is(t, W, "t") || is(t, W, "tab")).map(|t| if is(&t, W, "tab") { "\t" } else { t.text().unwrap_or("") }).collect();
        let text = norm_space(&text);
        let s = snip(&text);
        if let Some(ppr) = child(&p, W, "pPr") {
            if let Some(st) = child(&ppr, W, "pStyle").and_then(|n| wattr(&n, W, "val")) {
                let st = st.to_ascii_lowercase().replace([' ', '-', '_'], "");
                if st != "normal" && !s.is_empty() { push(f, "styles", format!("{st}: {s}")); }
            }
            if let Some(np) = child(&ppr, W, "numPr") {
                let lvl = child(&np, W, "ilvl").and_then(|n| wattr(&n, W, "val")).unwrap_or("0");
                if child(&np, W, "numId").and_then(|n| wattr(&n, W, "val")) != Some("0") { push(f, "lists", format!("level {lvl}: {s}")); }
            }
            if let Some(j) = child(&ppr, W, "jc").and_then(|n| wattr(&n, W, "val")) {
                let j = match j { "both" => "justify", "start" => "left", "end" => "right", o => o };
                if j != "left" && !s.is_empty() { push(f, "format", format!("align {j}: {s}")); }
            }
        }
        if !text.is_empty() { push(f, "text", text.clone()); }
        // Formatting as spans: adjacent runs with the same property join (a writer may
        // merge or split runs without changing how the text looks).
        let runs: Vec<_> = p.children().filter(|n| is(n, W, "r") || is(n, W, "hyperlink")).flat_map(|n| if is(&n, W, "r") { vec![n] } else { n.children().filter(|c| is(c, W, "r")).collect() }).collect();
        let mut spans: Vec<(String, String)> = Vec::new(); // (property, text) of the open span per property
        let mut open: BTreeMap<String, String> = BTreeMap::new();
        for r in &runs {
            let rt: String = r.children().filter(|t| is(t, W, "t")).filter_map(|t| t.text()).collect();
            if rt.is_empty() { continue; }
            let mut props: Vec<String> = Vec::new();
            if let Some(rpr) = child(r, W, "rPr") {
                for (tag, label) in [("b", "bold"), ("i", "italic"), ("strike", "strike"), ("u", "underline")] {
                    if child(&rpr, W, tag).is_some_and(|n| on(&n)) { props.push(label.to_string()); }
                }
                if let Some(c) = child(&rpr, W, "color").and_then(|n| wattr(&n, W, "val")) { if !c.eq_ignore_ascii_case("auto") && c != "000000" { props.push(format!("colour {}", c.to_ascii_uppercase())); } }
                if let Some(sz) = child(&rpr, W, "sz").and_then(|n| wattr(&n, W, "val")) { props.push(format!("size {sz}")); }
            }
            // Spans whose property this run lacks end here.
            let ended: Vec<String> = open.keys().filter(|k| !props.contains(k)).cloned().collect();
            for k in ended { let t = open.remove(&k).unwrap(); spans.push((k, t)); }
            for k in props { open.entry(k).or_default().push_str(&rt); }
        }
        spans.extend(open);
        for (k, t) in spans { let t = snip(&norm_space(&t)); if !t.is_empty() { push(f, "format", format!("{k}: {t}")); } }
        for fld in p.descendants().filter(|n| is(n, W, "instrText")).filter_map(|n| n.text()).chain(p.descendants().filter(|n| is(n, W, "fldSimple")).filter_map(|n| wattr(&n, W, "instr"))) {
            if let Some(w) = fld.split_whitespace().next() {
                let upper = w.to_ascii_uppercase();
                // HYPERLINK field codes normalize to <w:hyperlink> elements, checked under `links`.
                if upper != "HYPERLINK" { push(f, "fields", upper); }
            }
        }
    }
    for t in d.descendants().filter(|n| is(n, W, "tbl")) {
        let rows: Vec<_> = t.children().filter(|n| is(n, W, "tr")).collect();
        let cols = rows.iter().map(|r| r.children().filter(|n| is(n, W, "tc")).count()).max().unwrap_or(0);
        push(f, "tables", format!("table {}x{}", rows.len(), cols));
        for (ri, r) in rows.iter().enumerate() {
            for (ci, c) in r.children().filter(|n| is(n, W, "tc")).enumerate() {
                let text: String = c.descendants().filter(|n| is(n, W, "t")).filter_map(|n| n.text()).collect();
                let text = norm_space(&text);
                if !text.is_empty() { push(f, "tables", format!("cell {ri},{ci}: {}", snip(&text))); }
            }
        }
    }
    for e in d.descendants().filter(|n| n.tag_name().name() == "extent" && n.attribute("cx").is_some()) {
        let emu = |a: &str| e.attribute(a).and_then(|v| v.parse::<i64>().ok()).unwrap_or(0) / 12_700; // to points
        push(f, "images", format!("drawing {}x{} pt", emu("cx"), emu("cy")));
    }
}

// ---------------------------------------------------------------- Excel

pub fn xlsx(pkg: &Package) -> Result<Facts, String> {
    let wb_x = pkg.text("xl/workbook.xml").ok_or("no xl/workbook.xml")?;
    let wb = parse(&wb_x).ok_or("bad workbook.xml")?;
    let rels = pkg.rels("xl/workbook.xml");
    let shared: Vec<String> = pkg.text("xl/sharedStrings.xml").and_then(|x| {
        let d = parse(&x)?;
        Some(d.root_element().children().filter(|n| is(n, S, "si")).map(|si| si.descendants().filter(|t| is(t, S, "t") && !t.ancestors().any(|a| is(&a, S, "rPh"))).filter_map(|t| t.text()).collect()).collect())
    }).unwrap_or_default();
    let (formats, xf_fmt, xf_bold) = styles(pkg);
    let mut f = Facts::new();
    for sh in wb.descendants().filter(|n| is(n, S, "sheet")) {
        let name = sh.attribute("name").unwrap_or("?").to_string();
        push(&mut f, "sheets", format!("{name}{}", if sh.attribute("state").is_some_and(|s| s != "visible") { " (hidden)" } else { "" }));
        let Some(part) = sh.attribute((R, "id")).and_then(|id| rels.get(id)) else { continue };
        let Some(x) = pkg.text(part) else { continue };
        let Some(d) = parse(&x) else { continue };
        for c in d.descendants().filter(|n| is(n, S, "c")) {
            let r = c.attribute("r").unwrap_or("?");
            let v = child(&c, S, "v").and_then(|n| n.text()).unwrap_or("");
            let val = match c.attribute("t") {
                Some("s") => v.parse::<usize>().ok().and_then(|i| shared.get(i).cloned()).unwrap_or_default(),
                Some("inlineStr") => c.descendants().filter(|n| is(n, S, "t")).filter_map(|n| n.text()).collect(),
                Some("b") => if v == "1" { "TRUE".into() } else { "FALSE".into() },
                Some("str" | "e") => v.to_string(),
                _ => v.parse::<f64>().map(|x| format!("{}", (x * 1e9).round() / 1e9)).unwrap_or_else(|_| v.to_string()),
            };
            if !val.is_empty() { push(&mut f, "values", format!("{name}!{r}={}", snip(&val))); }
            if let Some(fm) = child(&c, S, "f") {
                // Every formula cell; and the text of those not in a shared group (a writer
                // may write shared formulas out cell by cell, which is the same sheet).
                push(&mut f, "formulas", format!("{name}!{r} has a formula"));
                if let (Some(t), false) = (fm.text(), fm.attribute("t") == Some("shared")) { push(&mut f, "formula text", format!("{name}!{r}={}", t.replace(' ', "").to_ascii_uppercase())); }
            }
            if let Some(s) = c.attribute("s").and_then(|s| s.parse::<usize>().ok()) {
                if let Some(code) = xf_fmt.get(s).and_then(|id| formats.get(id)) { if code != "General" { push(&mut f, "numfmt", format!("{name}!{r}={code}")); } }
                if xf_bold.get(s).copied().unwrap_or(false) && !val.is_empty() { push(&mut f, "format", format!("{name}!{r}=bold")); }
            }
        }
        for m in d.descendants().filter(|n| is(n, S, "mergeCell")) { push(&mut f, "merged", format!("{name}!{}", m.attribute("ref").unwrap_or("?"))); }
        for col in d.descendants().filter(|n| is(n, S, "col")) {
            // Only widths set by hand: a range at the default width (no customWidth) looks the same either way.
            if col.attribute("customWidth").is_some_and(|v| v == "1" || v == "true") {
                let w = col.attribute("width").and_then(|w| w.parse::<f64>().ok()).unwrap_or(0.0);
                let (a, b) = (col.attribute("min").unwrap_or("?"), col.attribute("max").unwrap_or("?"));
                let a_n: u32 = a.parse().unwrap_or(0);
                let b_n: u32 = b.parse().unwrap_or(0);
                // One fact per column (writers group ranges differently), columns 1..=1024.
                for i in a_n.max(1)..=b_n.min(1024) { push(&mut f, "layout", format!("{name} col {i} width {:.1}", w)); }
            }
        }
        for row in d.descendants().filter(|n| is(n, S, "row") && n.attribute("customHeight").is_some_and(|v| v == "1" || v == "true")) {
            let h = row.attribute("ht").and_then(|w| w.parse::<f64>().ok()).unwrap_or(0.0);
            push(&mut f, "layout", format!("{name} row {} height {:.1}", row.attribute("r").unwrap_or("?"), h));
        }
        for cf in d.descendants().filter(|n| is(n, S, "conditionalFormatting")) {
            for rule in cf.children().filter(|n| is(n, S, "cfRule")) { push(&mut f, "conditional", format!("{name}!{} {}", cf.attribute("sqref").unwrap_or("?"), rule.attribute("type").unwrap_or("?"))); }
        }
        if let Some(af) = d.descendants().find(|n| is(n, S, "autoFilter")) { push(&mut f, "tables", format!("{name} filter {}", af.attribute("ref").unwrap_or("?"))); }
        for rel in pkg.rels(part).values() {
            if rel.contains("/tables/") {
                if let Some(t) = pkg.text(rel).and_then(|x| parse(&x).map(|d| (d.root_element().attribute("displayName").unwrap_or("?").to_string(), d.root_element().attribute("ref").unwrap_or("?").to_string()))) { push(&mut f, "tables", format!("{name} table {} {}", t.0, t.1)); }
            }
            if rel.contains("/drawings/") {
                for dr in pkg.rels(rel).values() { if dr.contains("/charts/") { chart_facts(pkg, dr, &name, &mut f); } else if dr.contains("/media/") { push(&mut f, "images", format!("{name} picture")); } }
            }
        }
    }
    Ok(f)
}

/// Number format codes by id (with the built-in ones), and per cell style index its
/// format id and whether its font is bold.
fn styles(pkg: &Package) -> (BTreeMap<u32, String>, Vec<u32>, Vec<bool>) {
    let mut formats: BTreeMap<u32, String> = [(0, "General"), (1, "0"), (2, "0.00"), (3, "#,##0"), (4, "#,##0.00"), (9, "0%"), (10, "0.00%"), (11, "0.00E+00"),
        (12, "# ?/?"), (13, "# ??/??"), (14, "m/d/yyyy"), (15, "d-mmm-yy"), (16, "d-mmm"), (17, "mmm-yy"), (18, "h:mm AM/PM"), (19, "h:mm:ss AM/PM"),
        (20, "h:mm"), (21, "h:mm:ss"), (22, "m/d/yyyy h:mm"), (37, "#,##0 ;(#,##0)"), (38, "#,##0 ;[Red](#,##0)"), (39, "#,##0.00;(#,##0.00)"),
        (40, "#,##0.00;[Red](#,##0.00)"), (45, "mm:ss"), (46, "[h]:mm:ss"), (47, "mmss.0"), (48, "##0.0E+0"), (49, "@")]
        .into_iter().map(|(k, v)| (k, v.to_string())).collect();
    let (mut xf_fmt, mut xf_bold) = (Vec::new(), Vec::new());
    let Some(x) = pkg.text("xl/styles.xml") else { return (formats, xf_fmt, xf_bold) };
    let Some(d) = parse(&x) else { return (formats, xf_fmt, xf_bold) };
    for n in d.descendants().filter(|n| is(n, S, "numFmt")) {
        if let (Some(id), Some(code)) = (n.attribute("numFmtId").and_then(|v| v.parse().ok()), n.attribute("formatCode")) { formats.insert(id, code.to_string()); }
    }
    let bold_fonts: Vec<bool> = d.descendants().find(|n| is(n, S, "fonts")).map(|fs| fs.children().filter(|n| is(n, S, "font")).map(|f| child(&f, S, "b").is_some_and(|b| b.attribute("val").is_none_or(|v| v != "0" && v != "false"))).collect()).unwrap_or_default();
    if let Some(cx) = d.descendants().find(|n| is(n, S, "cellXfs")) {
        for xf in cx.children().filter(|n| is(n, S, "xf")) {
            xf_fmt.push(xf.attribute("numFmtId").and_then(|v| v.parse().ok()).unwrap_or(0));
            xf_bold.push(xf.attribute("fontId").and_then(|v| v.parse::<usize>().ok()).and_then(|i| bold_fonts.get(i).copied()).unwrap_or(false));
        }
    }
    (formats, xf_fmt, xf_bold)
}

// ---------------------------------------------------------------- PowerPoint

pub fn pptx(pkg: &Package) -> Result<Facts, String> {
    let pres_x = pkg.text("ppt/presentation.xml").ok_or("no ppt/presentation.xml")?;
    let pres = parse(&pres_x).ok_or("bad presentation.xml")?;
    let rels = pkg.rels("ppt/presentation.xml");
    let mut f = Facts::new();
    if let Some(sz) = pres.descendants().find(|n| is(n, P, "sldSz")) { push(&mut f, "page", format!("slide size {}x{}", sz.attribute("cx").unwrap_or("?"), sz.attribute("cy").unwrap_or("?"))); }
    let slides: Vec<String> = pres.descendants().filter(|n| is(n, P, "sldId")).filter_map(|n| n.attribute((R, "id")).and_then(|id| rels.get(id).cloned())).collect();
    for (i, part) in slides.iter().enumerate() {
        let n = i + 1;
        push(&mut f, "slides", format!("slide {n}"));
        let Some(x) = pkg.text(part) else { continue };
        let Some(d) = parse(&x) else { continue };
        for p in d.descendants().filter(|n| is(n, A, "p")) {
            let t: String = p.descendants().filter(|n| is(n, A, "t")).filter_map(|n| n.text()).collect();
            let t = norm_space(&t);
            if t.is_empty() { continue; }
            if p.ancestors().any(|a| is(&a, A, "tbl")) { continue; }
            push(&mut f, "text", format!("{n}: {t}"));
            for r in p.children().filter(|c| is(c, A, "r")) {
                let rt = snip(&r.descendants().filter(|c| is(c, A, "t")).filter_map(|c| c.text()).collect::<String>());
                let Some(rpr) = child(&r, A, "rPr") else { continue };
                if rt.is_empty() { continue; }
                if rpr.attribute("b") == Some("1") { push(&mut f, "format", format!("{n} bold: {rt}")); }
                if rpr.attribute("i") == Some("1") { push(&mut f, "format", format!("{n} italic: {rt}")); }
                if let Some(sz) = rpr.attribute("sz") { push(&mut f, "format", format!("{n} size {sz}: {rt}")); }
            }
        }
        for sp in d.descendants().filter(|n| is(n, P, "sp") || is(n, P, "pic") || is(n, P, "graphicFrame") || is(n, P, "cxnSp")) {
            // The shape's own transform (p:spPr/a:xfrm or p:xfrm), placeholders without one inherit it.
            let xfrm = sp.children().find(|c| is(c, P, "xfrm")).or_else(|| sp.children().find(|c| c.tag_name().name() == "spPr").and_then(|s| child(&s, A, "xfrm")));
            let kind = sp.tag_name().name();
            if let Some(x) = xfrm {
                let g = |tag: &str, a: &str| child(&x, A, tag).and_then(|n| n.attribute(a)).and_then(|v| v.parse::<i64>().ok()).unwrap_or(0) / 12_700;
                push(&mut f, "shapes", format!("{n} {kind} at {},{} size {}x{} pt", g("off", "x"), g("off", "y"), g("ext", "cx"), g("ext", "cy")));
            }
            if kind == "pic" { push(&mut f, "images", format!("{n} picture")); }
        }
        for t in d.descendants().filter(|n| is(n, A, "tbl")) {
            let rows: Vec<_> = t.children().filter(|c| is(c, A, "tr")).collect();
            let cols = rows.iter().map(|r| r.children().filter(|c| is(c, A, "tc")).count()).max().unwrap_or(0);
            push(&mut f, "tables", format!("{n} table {}x{}", rows.len(), cols));
            for (ri, r) in rows.iter().enumerate() {
                for (ci, c) in r.children().filter(|c| is(c, A, "tc")).enumerate() {
                    let text = norm_space(&c.descendants().filter(|x| is(x, A, "t")).filter_map(|x| x.text()).collect::<String>());
                    if !text.is_empty() { push(&mut f, "tables", format!("{n} cell {ri},{ci}: {}", snip(&text))); }
                }
            }
        }
        for rel in pkg.rels(part).values() {
            if rel.contains("/charts/") { chart_facts(pkg, rel, &format!("slide {n}"), &mut f); }
            if rel.contains("notesSlide") {
                if let Some(nd) = pkg.text(rel) {
                    if let Some(nd) = parse(&nd) {
                        let t = norm_space(&nd.descendants().filter(|x| is(x, P, "sp") && x.descendants().any(|ph| is(&ph, P, "ph") && ph.attribute("type") == Some("body"))).flat_map(|sp| sp.descendants().filter(|x| is(x, A, "t")).filter_map(|x| x.text()).collect::<Vec<_>>()).collect::<Vec<_>>().join(" "));
                        if !t.is_empty() { push(&mut f, "notes", format!("{n}: {}", snip(&t))); }
                    }
                }
            }
        }
    }
    Ok(f)
}

/// The facts of a file by its extension.
pub fn of(name: &str, bytes: &[u8]) -> Result<Facts, String> {
    let pkg = Package::read(bytes)?;
    match name.rsplit('.').next().map(|e| e.to_ascii_lowercase()).as_deref() {
        Some("docx") => docx(&pkg),
        Some("xlsx") => xlsx(&pkg),
        Some("pptx") => pptx(&pkg),
        e => Err(format!("unknown kind {e:?}")),
    }
}

/// Per category: facts in `before` missing from `after`, and facts only in `after`.
pub fn diff(before: &Facts, after: &Facts) -> BTreeMap<&'static str, (usize, Vec<String>, Vec<String>)> {
    let mut out = BTreeMap::new();
    let cats: std::collections::BTreeSet<&'static str> = before.keys().chain(after.keys()).copied().collect();
    for c in cats {
        let mut a: BTreeMap<&str, i64> = BTreeMap::new();
        for x in after.get(c).into_iter().flatten() { *a.entry(x).or_default() += 1; }
        let mut lost = Vec::new();
        let b = before.get(c).map_or(&[][..], |v| &v[..]);
        for x in b {
            match a.get_mut(x.as_str()) { Some(k) if *k > 0 => *k -= 1, _ => lost.push(x.clone()) }
        }
        let added: Vec<String> = a.into_iter().flat_map(|(k, n)| std::iter::repeat_n(k.to_string(), n.max(0) as usize)).collect();
        out.insert(c, (b.len(), lost, added));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn zip_of(files: &[(&str, &str)]) -> Vec<u8> {
        let mut z = zip::ZipWriter::new(Cursor::new(Vec::new()));
        for (n, x) in files { z.start_file(*n, zip::write::SimpleFileOptions::default()).unwrap(); z.write_all(x.as_bytes()).unwrap(); }
        z.finish().unwrap().into_inner()
    }

    #[test]
    fn word_facts_and_a_lost_bold_run() {
        let doc = |bold: &str| format!(r#"<w:document xmlns:w="{W}"><w:body>
            <w:p><w:pPr><w:pStyle w:val="Heading 1"/></w:pPr><w:r><w:t>Title</w:t></w:r></w:p>
            <w:p><w:r><w:rPr>{bold}</w:rPr><w:t>Hello</w:t></w:r><w:r><w:t xml:space="preserve"> world</w:t></w:r></w:p>
            <w:tbl><w:tr><w:tc><w:p><w:r><w:t>a</w:t></w:r></w:p></w:tc><w:tc><w:p/></w:tc></w:tr></w:tbl>
            <w:sectPr><w:pgSz w:w="11906" w:h="16838"/></w:sectPr></w:body></w:document>"#);
        let a = of("x.docx", &zip_of(&[("word/document.xml", &doc("<w:b/>"))])).unwrap();
        assert_eq!(a["text"], ["Title", "Hello world", "a"]);
        assert_eq!(a["styles"], ["heading1: Title"]);
        assert_eq!(a["format"], ["bold: Hello"]);
        assert_eq!(a["tables"], ["table 1x2", "cell 0,0: a"]);
        assert_eq!(a["page"], ["size 11906x16838 portrait"]);
        let b = of("x.docx", &zip_of(&[("word/document.xml", &doc(""))])).unwrap();
        let d = diff(&a, &b);
        assert_eq!(d["format"].1, ["bold: Hello"]);
        assert!(d["text"].1.is_empty());
    }

    #[test]
    fn excel_facts_resolve_shared_strings_and_formats() {
        let wb = format!(r#"<workbook xmlns="{S}" xmlns:r="{R}"><sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>"#);
        let rels = r#"<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>"#;
        let sheet = format!(r#"<worksheet xmlns="{S}"><cols><col min="1" max="2" width="20" customWidth="1"/></cols><sheetData>
            <row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" s="1"><v>0.5</v></c></row>
            <row r="2"><c r="A2"><f>SUM(B1, 1)</f><v>1.5</v></c></row></sheetData>
            <mergeCells><mergeCell ref="A3:B3"/></mergeCells></worksheet>"#);
        let sst = format!(r#"<sst xmlns="{S}"><si><t>Name</t></si></sst>"#);
        let styles = format!(r#"<styleSheet xmlns="{S}"><fonts><font/><font><b/></font></fonts><cellXfs><xf numFmtId="0" fontId="0"/><xf numFmtId="10" fontId="1"/></cellXfs></styleSheet>"#);
        let f = of("x.xlsx", &zip_of(&[("xl/workbook.xml", &wb), ("xl/_rels/workbook.xml.rels", rels), ("xl/worksheets/sheet1.xml", &sheet), ("xl/sharedStrings.xml", &sst), ("xl/styles.xml", &styles)])).unwrap();
        assert_eq!(f["values"], ["Data!A1=Name", "Data!B1=0.5", "Data!A2=1.5"]);
        assert_eq!(f["formulas"], ["Data!A2 has a formula"]);
        assert_eq!(f["formula text"], ["Data!A2=SUM(B1,1)"]);
        assert_eq!(f["numfmt"], ["Data!B1=0.00%"]);
        assert_eq!(f["format"], ["Data!B1=bold"]);
        assert_eq!(f["merged"], ["Data!A3:B3"]);
        assert_eq!(f["layout"], ["Data col 1 width 20.0", "Data col 2 width 20.0"]);
    }

    #[test]
    fn word_revisions_and_comments_are_fingerprinted_and_losses_caught() {
        let doc = |del_xml: &str, range_xml: &str| format!(
            r#"<w:document xmlns:w="{W}" xmlns:r="{R}"><w:body>
            <w:p>
              <w:pPr><w:pPrChange w:id="10" w:author="Alice" w:date="2026-01-01T00:00:00Z"><w:pPr/></w:pPrChange></w:pPr>
              <w:commentRangeStart w:id="0"/>
              <w:r><w:rPr><w:b/><w:rPrChange w:id="11" w:author="Alice" w:date="2026-01-01T00:00:00Z"><w:rPr/></w:rPrChange></w:rPr><w:t>Hello</w:t></w:r>
              <w:ins w:id="1" w:author="Alice" w:date="2026-01-01T00:00:00Z"><w:r><w:t> added</w:t></w:r>{del_xml}</w:ins>
              {range_xml}
            </w:p>
            </w:body></w:document>"#
        );
        let settings = format!(r#"<w:settings xmlns:w="{W}"><w:trackRevisions/></w:settings>"#);
        let comments = format!(r#"<w:comments xmlns:w="{W}"><w:comment w:id="0" w:author="Bob" w:date="2026-01-02T00:00:00Z" w:initials="B"><w:p><w:r><w:t>Check &amp; confirm &lt;this&gt;</w:t></w:r></w:p></w:comment></w:comments>"#);
        let comments_ex = format!(r#"<w15:commentsEx xmlns:w15="{W15}"><w15:commentEx w15:paraId="00000001" w15:done="1"/></w15:commentsEx>"#);
        let ct = r#"<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Override PartName="/word/comments.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml"/></Types>"#;
        let rels = r#"<Relationships><Relationship Id="rId1" Target="comments.xml"/></Relationships>"#;
        let nested_del = r#"<w:del w:id="2" w:author="Bob" w:date="2026-01-02T00:00:00Z"><w:r><w:delText>gone</w:delText></w:r></w:del>"#;
        let range_end = r#"<w:commentRangeEnd w:id="0"/><w:r><w:commentReference w:id="0"/></w:r>"#;

        let a = of("rev.docx", &zip_of(&[
            ("word/document.xml", &doc(nested_del, range_end)),
            ("word/settings.xml", &settings),
            ("word/comments.xml", &comments),
            ("word/commentsExtended.xml", &comments_ex),
            ("[Content_Types].xml", ct),
            ("word/_rels/document.xml.rels", rels),
        ])).unwrap();
        assert!(a["revisions"].contains(&"trackRevisions=on".to_string()));
        assert!(a["revisions"].iter().any(|s| s.starts_with("ins author=Alice") && s.contains("added")));
        assert!(a["revisions"].iter().any(|s| s.starts_with("del author=Bob") && s.contains("gone")));
        assert!(a["revisions"].iter().any(|s| s.starts_with("rPrChange author=Alice")));
        assert!(a["revisions"].iter().any(|s| s.starts_with("pPrChange author=Alice")));
        assert!(a["comments"].contains(&"package: comments part wired".to_string()));
        assert!(a["comments"].iter().any(|s| s.contains("Check & confirm <this>")));
        assert!(a["comments"].iter().any(|s| s.starts_with("range-start ")));
        assert!(a["comments"].iter().any(|s| s.starts_with("range-end ")));
        assert!(a["comments"].iter().any(|s| s.starts_with("ref ")));
        assert!(a["comments"].contains(&"resolved=1".to_string()));
        // Deleted text stays in revisions, never polluting visible paragraph text.
        assert!(!a["text"].iter().any(|t| t.contains("gone")));

        let b = of("rev.docx", &zip_of(&[
            ("word/document.xml", &doc("", "")),
            ("word/settings.xml", &settings),
            ("[Content_Types].xml", ct),
            ("word/_rels/document.xml.rels", rels),
        ])).unwrap();
        let d = diff(&a, &b);
        assert!(d["revisions"].1.iter().any(|s| s.contains("gone")));
        assert!(!d["comments"].1.is_empty());
    }

    #[test]
    fn relative_targets_resolve() {
        assert_eq!(resolve("ppt/slides", "../media/a.png"), "ppt/media/a.png");
        assert_eq!(resolve("xl", "/xl/worksheets/s.xml"), "xl/worksheets/s.xml");
        assert_eq!(resolve("", "word/document.xml"), "word/document.xml");
    }
}
