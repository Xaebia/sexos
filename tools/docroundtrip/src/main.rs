// SPDX-License-Identifier: GPL-3.0-only
//! docroundtrip: open real Office files with the engines our apps use, save them, and
//! report what the round trip kept (megawave 6 lane P10, "documents that open everything").
//!
//!   docroundtrip [--out DIR] [--min-kept PCT] [--min-total PCT] FILE...
//!
//! docx goes through WordCraft (Assuit), xlsx through GridCraft (Spreadeagle), pptx
//! through burlesque-core (Burlesque). For each file the facts of the original and of
//! the saved copy are read straight from their XML (fingerprint.rs, not through the
//! engines) and compared per category. Writes DIR/report.md and DIR/report.json, and the
//! saved copies as DIR/saved/NAME. Exit 1 when a file fails to open or save, or when any
//! file keeps less than --min-kept percent of its facts, or all files together less than
//! --min-total percent (defaults 0: report only).
mod fingerprint;
mod pdf;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

struct Row { name: String, kind: &'static str, error: Option<String>, total: usize, kept: usize, cats: Vec<(String, usize, Vec<String>, usize)>, bytes: (usize, usize), ms: u128 }

fn save_with_engine(path: &Path, bytes: &[u8]) -> Result<Vec<u8>, String> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
    let ext = name.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "docx" => {
            let doc = wordcraft_engine::io::open_bytes(name, bytes)?;
            wordcraft_engine::io::save_bytes(name, &doc)
        }
        "xlsx" => {
            let mut s = gridcraft_engine::Session::new();
            s.execute_headless("file.open", serde_json::json!({ "path": path.to_string_lossy() })).map_err(|e| e.to_string())?;
            let d = s.doc().map_err(|e| e.to_string())?;
            gridcraft_engine::io::save_file_bytes(&d.wb, name).map_err(|e| e.to_string())
        }
        "pptx" => {
            let deck = burlesque_core::deck::Deck::open_pptx(bytes).map_err(|e| format!("{e:?}"))?;
            deck.export_pptx().map_err(|e| format!("{e:?}"))
        }
        e => Err(format!("no engine for .{e}")),
    }
}

fn run(path: &Path, out: &Path) -> Row {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("?").to_string();
    let kind = match name.rsplit('.').next().map(|e| e.to_ascii_lowercase()).as_deref() { Some("docx") => "Assuit", Some("xlsx") => "Spreadeagle", Some("pptx") => "Burlesque", Some("pdf") => "Vellum", _ => "?" };
    let mut row = Row { name: name.clone(), kind, error: None, total: 0, kept: 0, cats: Vec::new(), bytes: (0, 0), ms: 0 };
    let bytes = match std::fs::read(path) { Ok(b) => b, Err(e) => { row.error = Some(e.to_string()); return row } };
    row.bytes.0 = bytes.len();
    if kind == "Vellum" { return run_pdf(row, &bytes, out); }
    let before = match fingerprint::of(&name, &bytes) { Ok(f) => f, Err(e) => { row.error = Some(format!("reading the original: {e}")); return row } };
    let t = std::time::Instant::now();
    // An engine that panics on a file is a failed open, not a crash of the report.
    let saved = std::panic::catch_unwind(|| save_with_engine(path, &bytes)).unwrap_or_else(|p| Err(format!("panic: {}", p.downcast_ref::<String>().cloned().or(p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default())));
    row.ms = t.elapsed().as_millis();
    let saved = match saved { Ok(s) => s, Err(e) => { row.error = Some(format!("open/save: {e}")); return row } };
    row.bytes.1 = saved.len();
    let _ = std::fs::create_dir_all(out.join("saved"));
    let _ = std::fs::write(out.join("saved").join(&name), &saved);
    let after = match fingerprint::of(&name, &saved) { Ok(f) => f, Err(e) => { row.error = Some(format!("reading the saved copy: {e}")); return row } };
    for (cat, (n, lost, added)) in fingerprint::diff(&before, &after) {
        row.total += n;
        row.kept += n - lost.len();
        row.cats.push((cat.to_string(), n, lost, added.len()));
    }
    row
}

/// PDF forms: fill, save incrementally and sign with Vellum's engine, then compare what
/// lopdf and hayro find in the result with what should be there.
fn run_pdf(mut row: Row, bytes: &[u8], out: &Path) -> Row {
    let t = std::time::Instant::now();
    let filled = std::panic::catch_unwind(|| pdf::fill_and_sign(bytes)).unwrap_or_else(|_| Err(String::from("panic")));
    row.ms = t.elapsed().as_millis();
    let filled = match filled { Ok(f) => f, Err(e) => { row.error = Some(format!("fill/sign: {e}")); return row } };
    row.bytes.1 = filled.saved.len();
    let _ = std::fs::create_dir_all(out.join("saved"));
    let _ = std::fs::write(out.join("saved").join(&row.name), &filled.saved);
    let (before, after) = match (pdf::expected(bytes, &filled), pdf::actual(bytes, &filled)) {
        (Ok(b), Ok(a)) => (b, a),
        (Err(e), _) | (_, Err(e)) => { row.error = Some(e); return row }
    };
    for (cat, (n, lost, added)) in fingerprint::diff(&before, &after) {
        row.total += n;
        row.kept += n - lost.len();
        row.cats.push((cat.to_string(), n, lost, added.len()));
    }
    // A field the engine refused to fill counts as lost.
    if !filled.skipped.is_empty() {
        row.total += filled.skipped.len();
        row.cats.push((String::from("fill"), filled.skipped.len(), filled.skipped, 0));
    }
    row
}

fn pct(k: usize, t: usize) -> f64 { if t == 0 { 100.0 } else { k as f64 * 100.0 / t as f64 } }

fn esc(s: &str) -> String { s.replace('|', "\\|").replace('\n', " ") }

fn main() {
    let mut args = std::env::args().skip(1);
    let mut out = PathBuf::from("docroundtrip-out");
    let mut min_kept = 0.0f64;
    let mut min_total = 0.0f64;
    let mut files = Vec::new();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--out" => out = PathBuf::from(args.next().expect("--out DIR")),
            "--min-kept" => min_kept = args.next().and_then(|v| v.parse().ok()).expect("--min-kept PCT"),
            "--min-total" => min_total = args.next().and_then(|v| v.parse().ok()).expect("--min-total PCT"),
            "-h" | "--help" => { println!("docroundtrip [--out DIR] [--min-kept PCT] [--min-total PCT] FILE..."); return }
            f => {
                let p = PathBuf::from(f);
                if p.is_dir() {
                    let mut v: Vec<PathBuf> = std::fs::read_dir(&p).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| matches!(e.to_str(), Some("docx" | "xlsx" | "pptx" | "pdf")))).collect();
                    v.sort();
                    files.extend(v);
                } else { files.push(p) }
            }
        }
    }
    std::fs::create_dir_all(&out).expect("output folder");
    let rows: Vec<Row> = files.iter().map(|f| run(f, &out)).collect();

    let mut md = String::from("# Document round trip\n\nEach file opened and saved by the engine its app uses; facts read from the XML before and after (docroundtrip, megawave 6 P10).\n\n");
    let ok = rows.iter().filter(|r| r.error.is_none()).count();
    let (tk, tt) = rows.iter().fold((0, 0), |a, r| (a.0 + r.kept, a.1 + r.total));
    let _ = writeln!(md, "**{ok} of {} files** opened and saved; **{:.1}%** of all facts kept ({tk} of {tt}).\n", rows.len(), pct(tk, tt));
    md.push_str("| File | App | Kept | Facts | Worst categories | Size before → after | ms |\n|---|---|---|---|---|---|---|\n");
    for r in &rows {
        if let Some(e) = &r.error { let _ = writeln!(md, "| {} | {} | **failed** | | {} | {} | {} |", r.name, r.kind, esc(e), r.bytes.0, r.ms); continue; }
        let mut worst: Vec<_> = r.cats.iter().filter(|c| !c.2.is_empty()).map(|c| (pct(c.1 - c.2.len(), c.1), c)).collect();
        worst.sort_by(|a, b| a.0.total_cmp(&b.0));
        let w: Vec<String> = worst.iter().take(3).map(|(p, c)| format!("{} {:.0}%", c.0, p)).collect();
        let _ = writeln!(md, "| {} | {} | {:.1}% | {} | {} | {} → {} | {} |", r.name, r.kind, pct(r.kept, r.total), r.total, if w.is_empty() { "-".into() } else { w.join(", ") }, r.bytes.0, r.bytes.1, r.ms);
    }
    // Category totals across files.
    let mut by_cat: std::collections::BTreeMap<(&str, &str), (usize, usize)> = Default::default();
    for r in rows.iter().filter(|r| r.error.is_none()) { for c in &r.cats { let e = by_cat.entry((r.kind, c.0.as_str())).or_default(); e.0 += c.1 - c.2.len(); e.1 += c.1; } }
    md.push_str("\n## By category\n\n| App | Category | Kept |\n|---|---|---|\n");
    for ((k, c), (kept, tot)) in &by_cat { if *tot > 0 { let _ = writeln!(md, "| {k} | {c} | {:.1}% ({kept}/{tot}) |", pct(*kept, *tot)); } }
    md.push_str("\n## What was lost (first 8 per category)\n");
    for r in rows.iter().filter(|r| r.error.is_none() && r.kept < r.total) {
        let _ = writeln!(md, "\n### {}\n", r.name);
        for c in r.cats.iter().filter(|c| !c.2.is_empty()) {
            let _ = writeln!(md, "- **{}** lost {} of {}{}: {}", c.0, c.2.len(), c.1, if c.3 > 0 { format!(" (and {} new)", c.3) } else { String::new() }, c.2.iter().take(8).map(|s| format!("`{}`", s.replace('`', "'"))).collect::<Vec<_>>().join(", "));
        }
    }
    std::fs::write(out.join("report.md"), &md).expect("report.md");
    let json: Vec<serde_json::Value> = rows.iter().map(|r| serde_json::json!({
        "file": r.name, "app": r.kind, "error": r.error, "facts": r.total, "kept": r.kept, "kept_pct": pct(r.kept, r.total), "ms": r.ms,
        "categories": r.cats.iter().map(|c| serde_json::json!({ "category": c.0, "facts": c.1, "lost": c.2, "added": c.3 })).collect::<Vec<_>>(),
    })).collect();
    std::fs::write(out.join("report.json"), serde_json::to_string_pretty(&json).unwrap()).expect("report.json");
    println!("[docroundtrip] files={} ok={} kept_pct={:.1} report={}", rows.len(), ok, pct(tk, tt), out.join("report.md").display());
    for r in &rows { println!("[docroundtrip.file] name={} app={} ok={} kept_pct={:.1} facts={}", r.name, r.kind, r.error.is_none() as u8, pct(r.kept, r.total), r.total); }
    let bad = rows.iter().any(|r| r.error.is_some() || pct(r.kept, r.total) < min_kept) || pct(tk, tt) < min_total;
    std::process::exit(if bad { 1 } else { 0 });
}
