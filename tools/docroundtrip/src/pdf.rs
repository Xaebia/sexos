// SPDX-License-Identifier: GPL-3.0-only
//! PDF forms through Vellum's engine (vellum-edit): fill every fillable field, save as an
//! incremental update, sign, and check the result with readers that are not ours.
//!
//! Facts of a PDF are read with lopdf (fields, values, appearances, pages) and hayro
//! (what each page looks like). `expected` is the original's facts with the values we
//! filled in, the original bytes kept, a signature that verifies, and every page looking
//! the same outside the filled fields; `of` reads what the saved file really has.

use std::collections::BTreeMap;

use lopdf::{Document, Object, ObjectId};
use vellum_edit::{Editor, FieldKind, FieldValue};

use crate::fingerprint::Facts;

/// The test key and certificate the round trip signs with (a P-256 test key, not a secret:
/// the same pair vellum-edit's own tests use).
const SCALAR: [u8; 32] = [
    0x15, 0xb6, 0xeb, 0x1d, 0x2f, 0xa7, 0xec, 0x84, 0xfc, 0x8d, 0x80, 0xef, 0x31, 0xbc, 0x5f, 0x6c,
    0x37, 0xdb, 0x2e, 0x88, 0x87, 0x94, 0x59, 0x32, 0xee, 0x00, 0xc7, 0x32, 0x2c, 0x42, 0xa7, 0xce,
];
const CERT: &[u8] = include_bytes!("../../../crates/vellum-edit/tests/fixtures/cms-test-cert.der");
const SIG_FIELD: &str = "SexOS round trip signature";

/// What the round trip did to one file.
pub struct Filled {
    pub saved: Vec<u8>,
    /// Field name -> the value as lopdf should read it back.
    pub values: BTreeMap<String, String>,
    /// Widgets of the fields we filled: (page index, rect), to look at them and around them.
    pub widgets: Vec<(usize, [f64; 4])>,
    pub signature: Option<String>,
    /// The signature widget we added (page 1), if any.
    pub added_sig: Option<[f64; 4]>,
    pub skipped: Vec<String>,
    pub dropped_usage_rights: bool,
}

fn push(f: &mut Facts, k: &'static str, v: String) { f.entry(k).or_default().push(v); }

/// A value for a field of this kind, as written and as read back.
fn test_value(name: &str, kind: &FieldKind, options: &[(String, String)], states: &[String]) -> Option<(FieldValue, String)> {
    match kind {
        FieldKind::Text { max_len, comb, .. } => {
            let mut s = format!("SexOS {}", name.rsplit('.').next().unwrap_or(name));
            if let Some(m) = max_len {
                s = if *comb { "1234567890".repeat(4) } else { s };
                s = s.chars().take(*m).collect();
            }
            if s.is_empty() { return None; }
            Some((FieldValue::Text(s.clone()), s))
        }
        FieldKind::Checkbox | FieldKind::Radio => {
            let on = states.last()?.clone();
            Some((FieldValue::State(on.clone()), format!("/{on}")))
        }
        FieldKind::ComboBox { .. } => {
            let (export, _) = options.last()?.clone();
            Some((FieldValue::Text(export.clone()), export))
        }
        FieldKind::ListBox { .. } => {
            let (export, _) = options.first()?.clone();
            Some((FieldValue::Choices(vec![export.clone()]), export))
        }
        _ => None,
    }
}

fn sign(ed: &Editor, field: &str) -> Result<Vec<u8>, String> {
    use p256::ecdsa::{Signature, SigningKey, signature::Signer};
    let key = SigningKey::from_slice(&SCALAR).map_err(|e| e.to_string())?;
    let point = key.verifying_key().to_encoded_point(false).as_bytes().to_vec();
    ed.embed_detached_signature_with(field, 4096, |first, second| {
        vellum_edit::cms::detached_p256_sha256(first, second, CERT, &point, |attrs| {
            let s: Signature = key.sign(attrs);
            Ok(s.to_der().as_bytes().to_vec())
        })
        .map_err(|e| vellum_edit::Error::BadValue(format!("CMS: {e:?}")))
    })
    .map_err(|e| format!("signing: {e:?}"))
}

/// Where the signature we add goes: the bottom left of page 1's crop box, 180 x 36 pt, or
/// smaller on a small page.
fn sig_rect(ed: &Editor) -> [f64; 4] {
    let b = ed.page_info(0).map(|p| p.crop_box).unwrap_or([0.0, 0.0, 612.0, 792.0]);
    let (x0, y0) = (b[0].min(b[2]), b[1].min(b[3]));
    let (w, h) = ((b[2] - b[0]).abs(), (b[3] - b[1]).abs());
    // At least the 12 pt the engine asks for, at most 180 x 36.
    let (sw, sh) = ((w * 0.5).clamp(12.0, 180.0), (h * 0.3).clamp(12.0, 36.0));
    let (mx, my) = (((w - sw) * 0.1).clamp(0.0, 36.0), ((h - sh) * 0.1).clamp(0.0, 36.0));
    [x0 + mx, y0 + my, x0 + mx + sw, y0 + my + sh]
}

/// Fills every field that can be filled, saves, then signs in a second update.
pub fn fill_and_sign(bytes: &[u8]) -> Result<Filled, String> {
    let mut ed = Editor::open(bytes.to_vec()).map_err(|e| format!("open: {e:?}"))?;
    // A Reader-extended form: drop the usage rights first, as Vellum does.
    let dropped_usage_rights = ed.drop_usage_rights().map_err(|e| format!("usage rights: {e:?}"))?;
    let mut values = BTreeMap::new();
    let mut widgets = Vec::new();
    let mut skipped = Vec::new();
    for f in ed.fields().map_err(|e| format!("fields: {e:?}"))? {
        if f.read_only { continue; }
        let Some((v, shown)) = test_value(&f.name, &f.kind, &f.options, &f.states) else { continue };
        match ed.set_field(&f.name, v) {
            Ok(()) => {
                values.insert(f.name.clone(), shown);
                widgets.extend(f.widgets.iter().filter_map(|(_, p, r)| p.map(|p| (p, *r))));
            }
            Err(e) => skipped.push(format!("{}: {e:?}", f.name)),
        }
    }
    let mut saved = if ed.is_modified() { ed.save_incremental().map_err(|e| format!("save: {e:?}"))? } else { bytes.to_vec() };
    // Sign: an empty signature field of the form's own, or one we add on page 1.
    let mut signature = None;
    let mut added_sig = None;
    let mut ed = Editor::open(saved.clone()).map_err(|e| format!("reopen: {e:?}"))?;
    let rights = ed.edit_rights().unwrap_or(vellum_edit::EditRights::Locked);
    if rights != vellum_edit::EditRights::Locked {
        let empty = ed.fields().ok().and_then(|fs| fs.into_iter().find(|f| f.kind == FieldKind::Signature && f.value == FieldValue::Empty && !f.read_only)).map(|f| f.name);
        let name = match empty {
            Some(n) => n,
            // A certified form may be signed in its own fields only.
            None if rights != vellum_edit::EditRights::Free => return Ok(Filled { saved, values, widgets, signature, added_sig, skipped, dropped_usage_rights }),
            None => {
                let rect = sig_rect(&ed);
                added_sig = Some(rect);
                ed.add_signature_field(0, SIG_FIELD, rect).map_err(|e| format!("signature field: {e:?}"))?;
                saved = ed.save_incremental().map_err(|e| format!("save: {e:?}"))?;
                ed = Editor::open(saved.clone()).map_err(|e| format!("reopen: {e:?}"))?;
                String::from(SIG_FIELD)
            }
        };
        saved = sign(&ed, &name)?;
        signature = Some(name);
    }
    Ok(Filled { saved, values, widgets, signature, added_sig, skipped, dropped_usage_rights })
}

fn text_of(o: &Object) -> Option<String> {
    let b = o.as_str().ok()?;
    Some(if b.starts_with(&[0xFE, 0xFF]) {
        let u: Vec<u16> = b[2..].chunks(2).map(|c| u16::from_be_bytes([c[0], *c.get(1).unwrap_or(&0)])).collect();
        String::from_utf16_lossy(&u)
    } else {
        b.iter().map(|c| *c as char).collect()
    })
}

fn value_of(doc: &Document, o: &Object) -> String {
    let o = doc.dereference(o).map(|(_, o)| o).unwrap_or(o);
    match o {
        Object::Name(n) => format!("/{}", String::from_utf8_lossy(n)),
        Object::String(..) => text_of(o).unwrap_or_default(),
        Object::Array(a) => a.iter().map(|x| value_of(doc, x)).collect::<Vec<_>>().join(", "),
        Object::Dictionary(_) => String::from("<dict>"),
        Object::Null => String::new(),
        other => format!("{other:?}"),
    }
}

/// Terminal fields: (full name, field type, value, has an appearance on every widget).
fn fields(doc: &Document) -> Vec<(String, String, String, bool)> {
    let mut out = Vec::new();
    let Ok(cat) = doc.catalog() else { return out };
    let Some(form) = cat.get(b"AcroForm").ok().and_then(|f| doc.dereference(f).ok()).and_then(|(_, f)| f.as_dict().ok()) else { return out };
    let Some(list) = form.get(b"Fields").ok().and_then(|f| doc.dereference(f).ok()).and_then(|(_, f)| f.as_array().ok()) else { return out };
    fn walk(doc: &Document, id: ObjectId, prefix: &str, ft: Option<String>, v: Option<Object>, depth: usize, out: &mut Vec<(String, String, String, bool)>) {
        if depth > 32 { return; }
        let Ok(d) = doc.get_dictionary(id) else { return };
        let name = d.get(b"T").ok().and_then(text_of);
        let full = match (&name, prefix.is_empty()) { (Some(n), true) => n.clone(), (Some(n), false) => format!("{prefix}.{n}"), (None, _) => prefix.to_string() };
        let ft = d.get(b"FT").ok().and_then(|o| o.as_name().ok()).map(|n| String::from_utf8_lossy(n).into_owned()).or(ft);
        let v = d.get(b"V").ok().cloned().or(v);
        let kids: Vec<ObjectId> = d.get(b"Kids").ok().and_then(|k| doc.dereference(k).ok()).and_then(|(_, k)| k.as_array().ok()).map(|a| a.iter().filter_map(|x| x.as_reference().ok()).collect()).unwrap_or_default();
        let field_kids: Vec<ObjectId> = kids.iter().copied().filter(|k| doc.get_dictionary(*k).is_ok_and(|kd| kd.has(b"T"))).collect();
        if !field_kids.is_empty() {
            for k in field_kids { walk(doc, k, &full, ft.clone(), v.clone(), depth + 1, out); }
            return;
        }
        let widgets: Vec<ObjectId> = if kids.is_empty() { vec![id] } else { kids };
        let ap = widgets.iter().all(|w| doc.get_dictionary(*w).is_ok_and(|wd| wd.has(b"AP")));
        let value = v.as_ref().map(|v| value_of(doc, v)).unwrap_or_default();
        out.push((full, ft.unwrap_or_default(), value, ap));
    }
    for f in list.iter().filter_map(|f| f.as_reference().ok()) { walk(doc, f, "", None, None, 0, &mut out); }
    out
}

/// Page renders at 72 dpi (RGBA), or None where hayro can't draw the file.
fn renders(bytes: &[u8]) -> Option<Vec<(usize, usize, Vec<u8>)>> {
    let pdf = hayro::hayro_syntax::Pdf::new(bytes.to_vec()).ok()?;
    let cache = hayro::RenderCache::new();
    let pages = pdf.pages();
    let mut out = Vec::new();
    for page in pages.iter().take(8) {
        let pm = hayro::render(page, &cache, &Default::default(), &Default::default(),
            &hayro::PixmapSettings { x_scale: 1.0, y_scale: 1.0, bg_color: hayro::vello_cpu::color::palette::css::WHITE });
        out.push((pm.width() as usize, pm.height() as usize, pm.data_as_u8_slice().to_vec()));
    }
    Some(out)
}

/// Facts any PDF has: pages, fields with their types, values and appearances.
pub fn of(bytes: &[u8]) -> Result<Facts, String> {
    let doc = Document::load_mem(bytes).map_err(|e| format!("lopdf: {e}"))?;
    let mut f = Facts::new();
    for (i, (_, id)) in doc.get_pages().iter().enumerate() {
        let b = doc.get_dictionary(*id).ok().and_then(|p| p.get(b"MediaBox").ok().and_then(|m| m.as_array().ok()).map(|a| a.iter().map(|x| x.as_float().unwrap_or(0.0)).collect::<Vec<_>>()));
        push(&mut f, "pages", format!("page {} box {:?}", i + 1, b.unwrap_or_default()));
    }
    for (name, ft, v, ap) in fields(&doc) {
        push(&mut f, "fields", format!("{name} {ft}"));
        if !v.is_empty() && ft != "Sig" { push(&mut f, "values", format!("{name} = {v}")); }
        if ap { push(&mut f, "appearances", format!("{name} drawn")); }
    }
    match renders(bytes) {
        Some(r) => for (i, _) in r.iter().enumerate() { push(&mut f, "renders", format!("page {} renders", i + 1)); },
        None => push(&mut f, "renders", String::from("file renders")),
    }
    Ok(f)
}

/// What the saved file must have: the original's facts, our values in place of theirs,
/// the original bytes first, a signature that verifies, and pages that look the same
/// outside the fields we filled while the filled fields show something new.
pub fn expected(original: &[u8], filled: &Filled) -> Result<Facts, String> {
    let mut f = of(original)?;
    let vals = f.entry("values").or_default();
    vals.retain(|v| !filled.values.keys().any(|k| v.starts_with(&format!("{k} = "))));
    for (k, v) in &filled.values { vals.push(format!("{k} = {v}")); }
    let apps = f.entry("appearances").or_default();
    for k in filled.values.keys() { if !apps.contains(&format!("{k} drawn")) { apps.push(format!("{k} drawn")); } }
    if let Some(s) = &filled.signature {
        let fields = f.entry("fields").or_default();
        if !fields.iter().any(|x| x.starts_with(&format!("{s} "))) { fields.push(format!("{s} Sig")); }
        push(&mut f, "signature", format!("{s} covers the whole file"));
        push(&mut f, "signature", format!("{s} verifies"));
    }
    push(&mut f, "update", String::from("original bytes kept"));
    if filled.dropped_usage_rights { push(&mut f, "update", String::from("Reader usage rights removed")); }
    if let Some(r) = renders(original) {
        for i in 0..r.len() {
            push(&mut f, "layout", format!("page {} same outside the fields", i + 1));
        }
        for (p, _) in &filled.widgets { let s = format!("page {} fields show their values", p + 1); if p < &r.len() && !f["layout"].contains(&s) { push(&mut f, "layout", s); } }
    }
    Ok(f)
}

/// The saved file's facts, including the checks only a before/after pair can make.
pub fn actual(original: &[u8], filled: &Filled) -> Result<Facts, String> {
    let saved = &filled.saved;
    let mut f = of(saved)?;
    if saved.starts_with(original) { push(&mut f, "update", String::from("original bytes kept")); }
    if filled.dropped_usage_rights && Editor::open(saved.clone()).ok().and_then(|e| e.has_usage_rights().ok()) == Some(false) {
        push(&mut f, "update", String::from("Reader usage rights removed"));
    }
    if let Some(s) = &filled.signature {
        if let Ok(ed) = Editor::open(saved.clone()) {
            if let Some(sig) = ed.signatures().ok().and_then(|v| v.into_iter().find(|x| &x.field_name == s)) {
                let r = &sig.byte_range;
                if r.len() == 2 && r[0].0 == 0 && (r[1].0 + r[1].1) as usize == saved.len() {
                    push(&mut f, "signature", format!("{s} covers the whole file"));
                    let (a, b) = (&saved[..r[0].1 as usize], &saved[r[1].0 as usize..]);
                    let gap = &saved[r[0].1 as usize..r[1].0 as usize];
                    let hex: Vec<u8> = gap.iter().copied().filter(|c| c.is_ascii_hexdigit()).collect();
                    let cms: Vec<u8> = hex.chunks(2).filter(|c| c.len() == 2).map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap_or("00"), 16).unwrap_or(0)).collect();
                    if vellum_edit::cms::verify_detached_p256_sha256(a, b, &cms).is_ok() { push(&mut f, "signature", format!("{s} verifies")); }
                }
            }
        }
    }
    if let (Some(before), Some(after)) = (renders(original), renders(saved)) {
        let pages = before.len().min(after.len());
        for i in 0..pages {
            let (w, h, a) = &before[i];
            let (w2, h2, b) = &after[i];
            if (w, h) != (w2, h2) { continue; }
            // The render shows the crop box: PDF x - left, top - PDF y.
            let crop = Editor::open(original.to_vec()).ok().and_then(|e| e.page_info(i).ok()).map(|p| p.crop_box).unwrap_or([0.0, 0.0, *w as f64, *h as f64]);
            let (left, top) = (crop[0].min(crop[2]), crop[1].max(crop[3]));
            let px = |r: [f64; 4]| [r[0].min(r[2]) - left - 2.0, top - r[1].max(r[3]) - 2.0, r[0].max(r[2]) - left + 2.0, top - r[1].min(r[3]) + 2.0];
            // Widget rects in pixels, grown 2 px for anti-aliasing; the signature we may add sits on page 1.
            let rects: Vec<[f64; 4]> = filled.widgets.iter().filter(|(p, _)| *p == i).map(|(_, r)| px(*r)).chain(filled.added_sig.filter(|_| i == 0).map(px)).collect();
            let inside = |x: usize, y: usize| rects.iter().any(|r| (x as f64) >= r[0] && (x as f64) <= r[2] && (y as f64) >= r[1] && (y as f64) <= r[3]);
            let (mut outside_diff, mut inside_diff) = (0usize, 0usize);
            for y in 0..*h {
                for x in 0..*w {
                    let k = (y * w + x) * 4;
                    let d = (0..3).map(|c| (a[k + c] as i32 - b[k + c] as i32).unsigned_abs()).max().unwrap_or(0);
                    if d > 24 { if inside(x, y) { inside_diff += 1 } else { outside_diff += 1 } }
                }
            }
            if outside_diff == 0 { push(&mut f, "layout", format!("page {} same outside the fields", i + 1)); }
            if inside_diff > 0 && filled.widgets.iter().any(|(p, _)| *p == i) { push(&mut f, "layout", format!("page {} fields show their values", i + 1)); }
        }
    }
    Ok(f)
}
