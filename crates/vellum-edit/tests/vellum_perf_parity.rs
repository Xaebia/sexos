//! Bit-exact parity, adversarial PDF security guards, and `--release` BEFORE->AFTER
//! performance benchmarks for `vellum-edit`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use vellum_edit::cos::{fmt_num, write_object, Dict, ObjId, Object, Stream};
use vellum_edit::{
    AnnotKind, AnnotStyle, Editor, Error, FieldValue, NewAnnot, NoteIcon, PdfDate, XrefStyle,
};

// ============================================================================
// Verbatim BEFORE baselines (copied from pre-optimization `origin/master`)
// ============================================================================

fn baseline_fmt_num(v: f64) -> String {
    if !v.is_finite() {
        return "0".into();
    }
    if (v - v.round()).abs() < 1e-6 {
        return format!("{}", v.round() as i64);
    }
    let mut s = format!("{v:.4}");
    while s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.pop();
    }
    if s == "-0" {
        s = "0".into();
    }
    s
}

fn baseline_is_regular(b: u8) -> bool {
    !matches!(
        b,
        b'\0'
            | b'\t'
            | b'\n'
            | b'\x0c'
            | b'\r'
            | b' '
            | b'('
            | b')'
            | b'<'
            | b'>'
            | b'['
            | b']'
            | b'{'
            | b'}'
            | b'/'
            | b'%'
    )
}

fn baseline_write_object(out: &mut Vec<u8>, obj: &Object) {
    match obj {
        Object::Null => out.extend_from_slice(b"null"),
        Object::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
        Object::Int(i) => out.extend_from_slice(i.to_string().as_bytes()),
        Object::Real(r) => {
            let short = baseline_fmt_num(*r);
            let exact = !r.is_finite() || short.parse::<f64>().is_ok_and(|v| v == *r);
            out.extend_from_slice(if exact { short } else { format!("{r}") }.as_bytes())
        }
        Object::Str(s) => baseline_write_string(out, s),
        Object::Name(n) => baseline_write_name(out, n),
        Object::Array(a) => {
            out.push(b'[');
            for (i, o) in a.iter().enumerate() {
                if i > 0 {
                    out.push(b' ');
                }
                baseline_write_object(out, o);
            }
            out.push(b']');
        }
        Object::Dict(d) => baseline_write_dict(out, d),
        Object::Stream(s) => {
            let mut d = s.dict.clone();
            d.set(b"Length", Object::Int(s.data.len() as i64));
            baseline_write_dict(out, &d);
            out.extend_from_slice(b"\nstream\n");
            out.extend_from_slice(&s.data);
            out.extend_from_slice(b"\nendstream");
        }
        Object::Ref(r) => out.extend_from_slice(format!("{} {} R", r.0, r.1).as_bytes()),
    }
}

fn baseline_write_dict(out: &mut Vec<u8>, d: &Dict) {
    out.extend_from_slice(b"<<");
    for (k, v) in &d.0 {
        baseline_write_name(out, k);
        out.push(b' ');
        baseline_write_object(out, v);
        out.push(b' ');
    }
    out.extend_from_slice(b">>");
}

fn baseline_write_name(out: &mut Vec<u8>, n: &[u8]) {
    out.push(b'/');
    for &b in n {
        if b == b'#' || !(0x21..=0x7e).contains(&b) || !baseline_is_regular(b) {
            out.extend_from_slice(format!("#{b:02X}").as_bytes());
        } else {
            out.push(b);
        }
    }
}

fn baseline_write_string(out: &mut Vec<u8>, s: &[u8]) {
    let binary = s
        .iter()
        .filter(|&&b| b < 0x20 && !matches!(b, b'\n' | b'\r' | b'\t') || b >= 0x7f)
        .count();
    if binary * 4 > s.len().max(1) {
        out.push(b'<');
        let mut h = String::with_capacity(s.len() * 2);
        for b in s {
            let _ = write!(h, "{b:02X}");
        }
        out.extend_from_slice(h.as_bytes());
        out.push(b'>');
        return;
    }
    out.push(b'(');
    for &b in s {
        match b {
            b'(' | b')' | b'\\' => {
                out.push(b'\\');
                out.push(b);
            }
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            0x20..=0x7e => out.push(b),
            _ => out.extend_from_slice(format!("\\{b:03o}").as_bytes()),
        }
    }
    out.push(b')');
}

fn baseline_xref_table_parse(data: &[u8], off: usize) -> BTreeMap<u32, (usize, u16)> {
    let is_white = |b: u8| matches!(b, b'\0' | b'\t' | b'\n' | b'\x0c' | b'\r' | b' ');
    let is_delim = |b: u8| {
        matches!(
            b,
            b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
        )
    };
    let mut pos = off;
    let skip_ws = |pos: &mut usize| {
        while let Some(&b) = data.get(*pos) {
            if is_white(b) {
                *pos += 1;
            } else {
                break;
            }
        }
    };
    let word = |pos: &mut usize| -> &[u8] {
        skip_ws(pos);
        let start = *pos;
        while let Some(&b) = data.get(*pos) {
            if is_white(b) || is_delim(b) {
                break;
            }
            *pos += 1;
        }
        &data[start..*pos]
    };
    let uint = |pos: &mut usize| -> Option<u64> {
        let save = *pos;
        let w = word(pos);
        if !w.is_empty() && w.iter().all(u8::is_ascii_digit) {
            std::str::from_utf8(w).ok()?.parse().ok()
        } else {
            *pos = save;
            None
        }
    };
    assert_eq!(word(&mut pos), b"xref");
    let mut map = BTreeMap::new();
    while let (Some(first), Some(count)) = (uint(&mut pos), uint(&mut pos)) {
        for i in 0..count {
            skip_ws(&mut pos);
            let line = &data[pos..pos + 18];
            let num = |s: &[u8]| std::str::from_utf8(s).ok().and_then(|s| s.trim().parse::<u64>().ok());
            let (o, g) = (num(&line[0..10]).unwrap(), num(&line[11..16]).unwrap());
            if line[17] == b'n' && (first + i) != 0 && o != 0 {
                map.insert((first + i) as u32, (o as usize, g as u16));
            }
            pos += 18;
        }
    }
    map
}

fn baseline_find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn baseline_ascii_hex_decode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 2);
    let mut hi = None;
    for &b in data {
        if b == b'>' {
            break;
        }
        let v = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => continue,
        };
        match hi.take() {
            Some(h) => out.push((h << 4) | v),
            None => hi = Some(v),
        }
    }
    if let Some(h) = hi {
        out.push(h << 4);
    }
    out
}

fn baseline_ascii85_decode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut group = [0u32; 5];
    let mut n = 0;
    let body = data.strip_prefix(b"<~").unwrap_or(data);
    for &b in body {
        match b {
            b'~' => break,
            b'z' if n == 0 => out.extend_from_slice(&[0; 4]),
            b'!'..=b'u' => {
                group[n] = (b - b'!') as u32;
                n += 1;
                if n == 5 {
                    let v = group.iter().fold(0u64, |acc, &d| acc * 85 + d as u64);
                    out.extend_from_slice(&(v as u32).to_be_bytes());
                    n = 0;
                }
            }
            _ => {}
        }
    }
    if n > 1 {
        for g in group.iter_mut().skip(n) {
            *g = 84;
        }
        let v = group.iter().fold(0u64, |acc, &d| acc * 85 + d as u64);
        out.extend_from_slice(&(v as u32).to_be_bytes()[..n - 1]);
    }
    out
}

// ============================================================================
// Synthetic PDF builders for parity, security, and performance benchmarks
// ============================================================================

fn build_large_table_pdf(num_pages: usize) -> (Vec<u8>, usize) {
    let mut out = b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let total_objs = 2 + num_pages * 2;
    let mut offs = vec![0usize; total_objs + 1];

    // 1: Catalog
    offs[1] = out.len();
    out.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

    // 2: Pages
    offs[2] = out.len();
    out.extend_from_slice(b"2 0 obj\n<< /Type /Pages /MediaBox [0 0 612 792] /Kids [");
    for i in 0..num_pages {
        let page_id = 3 + i * 2;
        out.extend_from_slice(format!("{page_id} 0 R ").as_bytes());
    }
    out.extend_from_slice(format!("] /Count {num_pages} >>\nendobj\n").as_bytes());

    for i in 0..num_pages {
        let page_id = 3 + i * 2;
        let stm_id = page_id + 1;
        offs[page_id] = out.len();
        out.extend_from_slice(
            format!(
                "{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /Contents {stm_id} 0 R /CropBox [0 0 612.25 792.5] >>\nendobj\n"
            )
            .as_bytes(),
        );
        let content = format!("0.5 g 10 10 100 20 re f\n% page {i} content stream payload\n");
        offs[stm_id] = out.len();
        out.extend_from_slice(
            format!(
                "{stm_id} 0 obj\n<< /Length {} >>\nstream\n{content}\nendstream\nendobj\n",
                content.len()
            )
            .as_bytes(),
        );
    }

    let xref_off = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", total_objs + 1).as_bytes());
    for &o in &offs[1..] {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R /ID [<00112233445566778899AABBCCDDEEFF> <00112233445566778899AABBCCDDEEFF>] >>\nstartxref\n{xref_off}\n%%EOF\n",
            total_objs + 1
        )
        .as_bytes(),
    );
    (out, xref_off)
}

fn build_large_xref_stream_pdf(num_pages: usize, objs_per_stm: usize) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut raw_objs: Vec<(u32, String)> = Vec::with_capacity(2 + num_pages);
    let mut kids = String::new();
    for i in 0..num_pages {
        let pid = 3 + i as u32;
        let _ = write!(kids, "{pid} 0 R ");
    }
    raw_objs.push((1, "<< /Type /Catalog /Pages 2 0 R >>".into()));
    raw_objs.push((
        2,
        format!("<< /Type /Pages /MediaBox [0 0 612 792] /Kids [{kids}] /Count {num_pages} >>"),
    ));
    for i in 0..num_pages {
        let pid = 3 + i as u32;
        raw_objs.push((
            pid,
            format!("<< /Type /Page /Parent 2 0 R /Rotate {} /UserUnit 1 >>", (i % 4) * 90),
        ));
    }

    let max_regular = raw_objs.last().unwrap().0;
    let num_stms = raw_objs.len().div_ceil(objs_per_stm);
    let first_stm_id = max_regular + 1;
    let xref_id = first_stm_id + num_stms as u32;
    let mut entries = vec![(0u8, 0u64, 65535u64); (xref_id + 1) as usize];

    for (s_idx, chunk) in raw_objs.chunks(objs_per_stm).enumerate() {
        let stm_id = first_stm_id + s_idx as u32;
        let mut header = String::new();
        let mut body = String::new();
        for (idx_in_stm, (obj_id, obj_body)) in chunk.iter().enumerate() {
            let _ = write!(header, "{obj_id} {} ", body.len());
            body.push_str(obj_body);
            body.push('\n');
            entries[*obj_id as usize] = (2, stm_id as u64, idx_in_stm as u64);
        }
        let combined = format!("{header}{body}");
        let z = miniz_oxide::deflate::compress_to_vec_zlib(combined.as_bytes(), 4);
        entries[stm_id as usize] = (1, out.len() as u64, 0);
        out.extend_from_slice(
            format!(
                "{stm_id} 0 obj\n<< /Type /ObjStm /N {} /First {} /Filter /FlateDecode /Length {} >>\nstream\n",
                chunk.len(),
                header.len(),
                z.len()
            )
            .as_bytes(),
        );
        out.extend_from_slice(&z);
        out.extend_from_slice(b"\nendstream\nendobj\n");
    }

    let xref_off = out.len();
    entries[xref_id as usize] = (1, xref_off as u64, 0);
    let mut raw = Vec::with_capacity(entries.len() * 8);
    let mut prev = [0u8; 7];
    for &(t, a, b) in &entries {
        let mut row = [0u8; 7];
        row[0] = t;
        row[1..5].copy_from_slice(&(a as u32).to_be_bytes());
        row[5..7].copy_from_slice(&(b as u16).to_be_bytes());
        raw.push(2); // PNG Up predictor
        for k in 0..7 {
            raw.push(row[k].wrapping_sub(prev[k]));
        }
        prev = row;
    }
    let z = miniz_oxide::deflate::compress_to_vec_zlib(&raw, 4);
    out.extend_from_slice(
        format!(
            "{xref_id} 0 obj\n<< /Type /XRef /Size {} /W [1 4 2] /Root 1 0 R /Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 7 >> /Length {} >>\nstream\n",
            xref_id + 1,
            z.len()
        )
        .as_bytes(),
    );
    out.extend_from_slice(&z);
    out.extend_from_slice(format!("\nendstream\nendobj\nstartxref\n{xref_off}\n%%EOF\n").as_bytes());
    out
}

/// Multi-page AcroForm PDF whose widgets deliberately omit `/P` (valid PDF), testing the
/// page lookup path that used to be O(F * P * A).
fn build_form_without_parent_p(num_pages: usize, fields_per_page: usize) -> Vec<u8> {
    let mut out = b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut objs: Vec<(u32, String)> = Vec::new();
    let mut next_id = 3u32;
    let mut page_ids = Vec::with_capacity(num_pages);
    let mut field_ids = Vec::with_capacity(num_pages * fields_per_page);

    for p in 0..num_pages {
        let pid = next_id;
        next_id += 1;
        page_ids.push(pid);
        let mut annots = String::new();
        for f in 0..fields_per_page {
            let fid = next_id;
            next_id += 1;
            field_ids.push(fid);
            let _ = write!(annots, "{fid} 0 R ");
            let y = 20 + (f % 20) * 30;
            objs.push((
                fid,
                format!(
                    "<< /Type /Annot /Subtype /Widget /FT /Tx /T (p{p}_f{f}) /V (val_{p}_{f}) /Rect [20 {y} 180 {}] /F 4 /DA (/Helv 10 Tf 0 g) >>",
                    y + 20
                ),
            ));
        }
        objs.push((
            pid,
            format!("<< /Type /Page /Parent 2 0 R /Annots [{annots}] >>"),
        ));
    }

    let kids: String = page_ids.iter().map(|id| format!("{id} 0 R ")).collect();
    let fields: String = field_ids.iter().map(|id| format!("{id} 0 R ")).collect();
    objs.push((
        1,
        format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{fields}] >> >>"),
    ));
    objs.push((
        2,
        format!("<< /Type /Pages /MediaBox [0 0 612 792] /Kids [{kids}] /Count {num_pages} >>"),
    ));
    objs.sort_by_key(|(id, _)| *id);

    let size = next_id as usize;
    let mut offs = vec![0usize; size];
    for (id, body) in &objs {
        offs[*id as usize] = out.len();
        out.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    let xref_off = out.len();
    out.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for &o in &offs[1..] {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n")
            .as_bytes(),
    );
    out
}

fn ascii85_encode(data: &[u8]) -> Vec<u8> {
    let mut out = b"<~".to_vec();
    for chunk in data.chunks(4) {
        if chunk.len() == 4 && chunk == [0, 0, 0, 0] {
            out.push(b'z');
            continue;
        }
        let mut buf = [0u8; 4];
        buf[..chunk.len()].copy_from_slice(chunk);
        let mut val = u32::from_be_bytes(buf);
        let mut digits = [0u8; 5];
        for i in (0..5).rev() {
            digits[i] = (val % 85) as u8 + b'!';
            val /= 85;
        }
        out.extend_from_slice(&digits[..chunk.len() + 1]);
    }
    out.extend_from_slice(b"~>");
    out
}

// ============================================================================
// 1. Bit-exact parity tests
// ============================================================================

#[test]
fn parity_fmt_num_and_write_object_bit_exact() {
    let floats: Vec<f64> = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        42.0,
        -999999.0,
        0.5,
        -0.5,
        0.125,
        0.0625,
        0.03125, // exact half-to-even midpoint at 4 decimal places!
        0.00005,
        0.00015,
        0.00025,
        0.0001,
        0.005,
        0.45f32 as f64,
        0.45f64,
        0.9f32 as f64,
        1.0 / 3.0,
        -1.0 / 3.0,
        -0.00001,
        1e-7,
        -1e-7,
        595.303937007874,
        841.889763779528,
        1e11,
        1e12,
        1e15,
        9_007_199_254_740_992.0,
        1e20,
        -1e20,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    for &v in &floats {
        assert_eq!(
            fmt_num(v),
            baseline_fmt_num(v),
            "fmt_num mismatch for {v:?}"
        );
    }

    // Sweep 2,000 fractional coordinates covering every rounding edge case.
    for i in -1000..=1000 {
        let v = i as f64 * 0.0003125;
        assert_eq!(fmt_num(v), baseline_fmt_num(v), "sweep fmt_num for {v:?}");
        let mut a = Vec::new();
        let mut b = Vec::new();
        write_object(&mut a, &Object::Real(v));
        baseline_write_object(&mut b, &Object::Real(v));
        assert_eq!(a, b, "write_object Real mismatch for {v:?}");
    }

    // Complex heterogeneous object tree: integers (including extremes), reals, names with escapes,
    // literal strings with escapes/octals, binary hex strings, nested arrays/dicts, streams, refs.
    let mut big_dict = Dict::new();
    for i in 0..40 {
        big_dict.set(format!("Key_{i}#Sp/Ac").as_bytes(), Object::Int(i as i64 * 1000 - 5000));
    }
    big_dict.set(b"MinI64", Object::Int(i64::MIN));
    big_dict.set(b"MaxI64", Object::Int(i64::MAX));
    big_dict.set(
        b"Reals",
        Object::Array(floats.iter().copied().map(Object::Real).collect()),
    );
    big_dict.set(
        b"LitStr",
        Object::Str(b"Hello (world) \\ \n\r\t \x01\x02\x7f plain text".to_vec()),
    );
    big_dict.set(b"HexStr", Object::Str((0u8..=255).collect()));
    big_dict.set(
        b"Refs",
        Object::Array(vec![
            Object::Ref(ObjId(0, 0)),
            Object::Ref(ObjId(123456, 65535)),
            Object::Bool(true),
            Object::Bool(false),
            Object::Null,
        ]),
    );
    let stream_obj = Object::Stream(Stream {
        dict: big_dict.clone(),
        data: vec![0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x11, 0x22, 0x33],
    });
    let stream_with_existing_len = Object::Stream(Stream {
        dict: Dict::new()
            .with(b"Type", Object::name("XObject"))
            .with(b"Length", Object::Int(999))
            .with(b"Subtype", Object::name("Form")),
        data: b"0 0 10 10 re f".to_vec(),
    });

    for obj in [Object::Dict(big_dict), stream_obj, stream_with_existing_len] {
        let mut after = Vec::new();
        let mut before = Vec::new();
        write_object(&mut after, &obj);
        baseline_write_object(&mut before, &obj);
        assert_eq!(after, before, "write_object output diverged from baseline");
    }
}

#[test]
fn parity_large_table_xref_stream_repair_and_forms() {
    // 1. Classic xref table multi-page open + edit + save + reopen.
    let (table_pdf, _) = build_large_table_pdf(60);
    let mut ed = Editor::open(table_pdf.clone()).unwrap();
    assert_eq!(ed.xref_style(), XrefStyle::Table);
    assert_eq!(ed.page_count(), 60);
    assert_eq!(ed.page_info(59).unwrap().crop_box, [0.0, 0.0, 612.25, 792.5]);
    ed.add_annotation(
        59,
        &NewAnnot {
            kind: AnnotKind::Ink {
                strokes: vec![(0..50).map(|i| (10.0 + i as f64 * 2.5, 20.0 + (i % 7) as f64 * 3.125)).collect()],
                width: 2.0,
            },
            style: AnnotStyle {
                color: [0.2, 0.4, 0.8],
                opacity: 0.75,
                author: Some("Perf Tester".into()),
                contents: Some("Ink note".into()),
                date: Some(PdfDate {
                    year: 2026,
                    month: 12,
                    day: 31,
                    hour: 23,
                    minute: 59,
                    second: 59,
                    utc_offset_minutes: 0,
                }),
            },
        },
    )
    .unwrap();
    let saved = ed.save_incremental().unwrap();
    assert!(saved.starts_with(&table_pdf));
    let reopened = Editor::open(saved).unwrap();
    assert_eq!(reopened.page_count(), 60);
    assert_eq!(reopened.annotations(59).unwrap().len(), 1);
    assert_eq!(reopened.annotations(59).unwrap()[0].ink[0].len(), 50);

    // 2. XRef stream + PNG Up predictor + multiple Flate ObjStms.
    let stream_pdf = build_large_xref_stream_pdf(120, 15);
    let mut ed2 = Editor::open(stream_pdf.clone()).unwrap();
    assert_eq!(ed2.xref_style(), XrefStyle::Stream);
    assert_eq!(ed2.page_count(), 120);
    for p in [0, 1, 59, 119] {
        assert_eq!(ed2.page_info(p).unwrap().rotate, ((p % 4) * 90) as i32);
    }
    ed2.add_annotation(
        0,
        &NewAnnot {
            kind: AnnotKind::FreeText {
                rect: [20.0, 20.0, 200.0, 120.0],
                text: "Supercalifragilisticexpialidocious wrapped line with multiple words and\nsecond paragraph".into(),
                font_size: 11.0,
            },
            style: AnnotStyle::default(),
        },
    )
    .unwrap();
    let saved2 = ed2.save_incremental().unwrap();
    assert!(saved2.starts_with(&stream_pdf));
    assert_eq!(Editor::open(saved2).unwrap().annotations(0).unwrap().len(), 1);

    // 3. Broken xref triggers SWAR repair and round-trips cleanly.
    let mut broken = table_pdf.clone();
    let sx = baseline_find(&broken, b"startxref").unwrap();
    broken.truncate(sx);
    broken.extend_from_slice(b"startxref\n1\n%%EOF\n");
    let ed_rep = Editor::open(broken).unwrap();
    assert_eq!(ed_rep.xref_style(), XrefStyle::Repaired);
    assert_eq!(ed_rep.page_count(), 60);

    // 4. Multi-page form without `/P` on widgets resolves exact page indices and fills cleanly.
    let form_pdf = build_form_without_parent_p(12, 8);
    let mut ed_form = Editor::open(form_pdf).unwrap();
    let fields = ed_form.fields().unwrap();
    assert_eq!(fields.len(), 96);
    for (idx, f) in fields.iter().enumerate() {
        let expected_page = idx / 8;
        assert_eq!(f.widgets[0].1, Some(expected_page), "widget page mismatch for {}", f.name);
    }
    ed_form
        .set_field("p11_f7", FieldValue::Text("Updated fast value".into()))
        .unwrap();
    let saved_form = ed_form.save_incremental().unwrap();
    let reopened_form = Editor::open(saved_form).unwrap();
    assert_eq!(
        reopened_form
            .fields()
            .unwrap()
            .into_iter()
            .find(|f| f.name == "p11_f7")
            .unwrap()
            .value,
        FieldValue::Text("Updated fast value".into())
    );

    // 5. XRef stream using ASCIIHexDecode and ASCII85Decode chained/standalone.
    for use_a85 in [false, true] {
        let mut pdf = b"%PDF-1.7\n".to_vec();
        let o1 = pdf.len();
        pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
        let o2 = pdf.len();
        pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 200 200] >>\nendobj\n");
        let o3 = pdf.len();
        pdf.extend_from_slice(b"3 0 obj\n<< /Type /Page /Parent 2 0 R >>\nendobj\n");
        let xref_off = pdf.len();
        let mut raw = Vec::new();
        raw.extend_from_slice(&[0, 0, 0, 0, 0, 0xff, 0xff]);
        for off in [o1, o2, o3, xref_off] {
            raw.push(1);
            raw.extend_from_slice(&(off as u32).to_be_bytes());
            raw.extend_from_slice(&0u16.to_be_bytes());
        }
        let (filter, encoded) = if use_a85 {
            ("ASCII85Decode", ascii85_encode(&raw))
        } else {
            let mut hex: Vec<u8> = raw
                .iter()
                .flat_map(|b| format!("{b:02X}").into_bytes())
                .collect();
            hex.push(b'>');
            ("ASCIIHexDecode", hex)
        };
        if use_a85 {
            assert_eq!(baseline_ascii85_decode(&encoded), raw);
        } else {
            assert_eq!(baseline_ascii_hex_decode(&encoded), raw);
        }
        pdf.extend_from_slice(
            format!(
                "4 0 obj\n<< /Type /XRef /Size 5 /W [1 4 2] /Root 1 0 R /Filter /{filter} /Length {} >>\nstream\n",
                encoded.len()
            )
            .as_bytes(),
        );
        pdf.extend_from_slice(&encoded);
        pdf.extend_from_slice(format!("\nendstream\nendobj\nstartxref\n{xref_off}\n%%EOF\n").as_bytes());
        let ed_codec = Editor::open(pdf).unwrap();
        assert_eq!(ed_codec.page_count(), 1);
    }
}

// ============================================================================
// 2. Malformed / deep-nesting / huge-stream / sparse-ID PDF security tests
// ============================================================================

#[test]
fn security_deep_nesting_huge_stream_and_sparse_ids_rejected_safely() {
    // 1. Deeply nested arrays (> 64 levels) must fail cleanly without stack overflow.
    let mut deep_arr = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R /Bad ".to_vec();
    deep_arr.extend(std::iter::repeat(b'[').take(512));
    deep_arr.extend_from_slice(b"1");
    deep_arr.extend(std::iter::repeat(b']').take(512));
    deep_arr.extend_from_slice(b" >>\nendobj\n2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    let x = deep_arr.len();
    deep_arr.extend_from_slice(
        format!("xref\n0 3\n0000000000 65535 f \n0000000009 00000 n \n0000001090 00000 n \ntrailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n")
            .as_bytes(),
    );
    assert!(Editor::open(deep_arr).is_err());

    // 2. Deeply nested dictionaries (> 64 levels) must fail cleanly without stack overflow.
    let mut deep_dict = b"%PDF-1.7\n1 0 obj\n".to_vec();
    for _ in 0..256 {
        deep_dict.extend_from_slice(b"<< /A ");
    }
    deep_dict.extend_from_slice(b"1");
    for _ in 0..256 {
        deep_dict.extend_from_slice(b" >>");
    }
    deep_dict.extend_from_slice(b"\nendobj\nstartxref\n999999\n%%EOF\n");
    assert!(Editor::open(deep_dict).is_err());

    // 3. Tiny PDF with huge sparse object ID (999_999_999) in xref table must NOT OOM dense XrefTable!
    let mut sparse_pdf = b"%PDF-1.7\n".to_vec();
    let o1 = sparse_pdf.len();
    sparse_pdf.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let o2 = sparse_pdf.len();
    sparse_pdf.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    let o_huge = sparse_pdf.len();
    sparse_pdf.extend_from_slice(b"999999999 0 obj\n<< /Dummy true >>\nendobj\n");
    let x = sparse_pdf.len();
    sparse_pdf.extend_from_slice(
        format!(
            "xref\n0 3\n0000000000 65535 f \n{o1:010} 00000 n \n{o2:010} 00000 n \n999999999 1\n{o_huge:010} 00000 n \ntrailer\n<< /Size 1000000000 /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n"
        )
        .as_bytes(),
    );
    let ed_sparse = Editor::open(sparse_pdf).unwrap();
    assert_eq!(ed_sparse.page_count(), 0);

    // 4. Huge declared xref subsection count (`0 4000000000`) on tiny buffer must fail fast without OOM.
    let mut huge_count = b"%PDF-1.7\n".to_vec();
    let x = huge_count.len();
    huge_count.extend_from_slice(
        format!("xref\n0 4000000000\n0000000000 65535 f \ntrailer\n<< /Size 1 /Root 1 0 R >>\nstartxref\n{x}\n%%EOF\n")
            .as_bytes(),
    );
    assert!(Editor::open(huge_count).is_err());

    // 5. Invalid ASCII85 overflow (`uuuuu`) rejected cleanly without panic.
    let mut bad_a85 = b"%PDF-1.7\n".to_vec();
    let x = bad_a85.len();
    bad_a85.extend_from_slice(
        b"1 0 obj\n<< /Type /XRef /Size 2 /W [1 4 2] /Root 9 0 R /Filter /ASCII85Decode /Length 7 >>\nstream\nuuuuu~>\nendstream\nendobj\n",
    );
    bad_a85.extend_from_slice(format!("startxref\n{x}\n%%EOF\n").as_bytes());
    assert!(Editor::open(bad_a85).is_err());

    // 5b. High-ratio ASCII85 'z' bomb (> 64 MiB expansion from 16.5 MiB 'z' stream) rejected without OOM.
    let mut a85_bomb = b"%PDF-1.7\n".to_vec();
    let x = a85_bomb.len();
    let z_len = 16 * 1024 * 1024 + 4096;
    a85_bomb.extend_from_slice(
        format!(
            "1 0 obj\n<< /Type /XRef /Size 2 /W [1 4 2] /Root 9 0 R /Filter /ASCII85Decode /Length {} >>\nstream\n",
            z_len + 2
        )
        .as_bytes(),
    );
    a85_bomb.extend(std::iter::repeat(b'z').take(z_len));
    a85_bomb.extend_from_slice(format!("~>\nendstream\nendobj\nstartxref\n{x}\n%%EOF\n").as_bytes());
    assert!(Editor::open(a85_bomb).is_err());

    // 6. Cyclic `/Prev` chain in xref must terminate cleanly (1024 hop guard).
    let mut cyclic_prev = b"%PDF-1.7\n".to_vec();
    let o1 = cyclic_prev.len();
    cyclic_prev.extend_from_slice(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    let o2 = cyclic_prev.len();
    cyclic_prev.extend_from_slice(b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n");
    let x = cyclic_prev.len();
    cyclic_prev.extend_from_slice(
        format!(
            "xref\n0 3\n0000000000 65535 f \n{o1:010} 00000 n \n{o2:010} 00000 n \ntrailer\n<< /Size 3 /Root 1 0 R /Prev {x} >>\nstartxref\n{x}\n%%EOF\n"
        )
        .as_bytes(),
    );
    let ed_cyc = Editor::open(cyclic_prev).unwrap();
    assert_eq!(ed_cyc.page_count(), 0);

    // 7. Non-PDF rejected.
    assert_eq!(Editor::open(b"not a pdf at all".to_vec()).err(), Some(Error::NotPdf));

    // 8. Truncated stream with overflowing `/Length 9223372036854775807` and no `endstream`.
    let mut overflow_len = b"%PDF-1.7\n1 0 obj\n<< /Length 9223372036854775807 >>\nstream\nabcdef\n".to_vec();
    overflow_len.extend_from_slice(b"startxref\n9999\n%%EOF\n");
    assert!(Editor::open(overflow_len).is_err());

    // 9. Signed PDF forms selftest (verifies CMS, DocMDP/UR3, signature integrity remain intact).
    let report = vellum_edit::selftest::forms_selftest().unwrap();
    assert!(report.usage_rights_removed && report.original_kept && report.signed && report.signature_verifies);

    // 10. Encrypted PDFs (RC4-128, AES-128, AES-256) open, fill, save encrypted, and round-trip.
    for (name, bytes) in [
        ("rc4-128", &include_bytes!("fixtures/encrypted-rc4-128.pdf")[..]),
        ("aes-128", &include_bytes!("fixtures/encrypted-aes-128.pdf")[..]),
        ("aes-256", &include_bytes!("fixtures/encrypted-aes-256.pdf")[..]),
    ] {
        let mut editor = Editor::open(bytes.to_vec()).unwrap_or_else(|e| panic!("{name}: {e}"));
        editor
            .set_field("foo", FieldValue::Text("Filled (encrypted)".into()))
            .unwrap();
        let saved = editor.save_incremental().unwrap();
        assert!(saved.starts_with(bytes), "{name}: incremental prefix");
        assert!(
            !saved.windows(18).any(|w| w == b"Filled (encrypted)"),
            "{name}: written encrypted"
        );
        let back = Editor::open(saved).unwrap();
        let foo = back
            .fields()
            .unwrap()
            .into_iter()
            .find(|f| f.name == "foo")
            .unwrap();
        assert_eq!(foo.value, FieldValue::Text("Filled (encrypted)".into()), "{name}");
    }
}

// ============================================================================
// 3. `--release` `black_box` BEFORE -> AFTER Benchmarks
// ============================================================================

#[test]
fn bench_vellum_before_vs_after() {
    // Bench 1: COS Object Serialization (dicts, refs, ints, reals, binary hex, literal strings, streams)
    let mut corpus = Vec::with_capacity(400);
    for i in 0..400u32 {
        let mut d = Dict::new();
        d.set(b"Type", Object::name("Annot"));
        d.set(b"Subtype", Object::name("Highlight"));
        d.set(b"P", Object::Ref(ObjId(i + 10, 0)));
        d.set(
            b"Rect",
            Object::Array(vec![
                Object::Real(18.5 + i as f64 * 0.25),
                Object::Real(145.125),
                Object::Real(140.75),
                Object::Real(170.0),
            ]),
        );
        d.set(b"F", Object::Int(4));
        d.set(b"T", Object::Str(b"Author (Name) \\ Test\nLine".to_vec()));
        d.set(b"ID", Object::Str((0u8..64).map(|b| b.wrapping_add(i as u8)).collect()));
        corpus.push(Object::Stream(Stream {
            dict: d,
            data: vec![0x20u8; 64],
        }));
    }

    let iters_ser = if cfg!(debug_assertions) { 5 } else { 200 };
    let mut before_buf = Vec::new();
    let t0 = Instant::now();
    for _ in 0..iters_ser {
        before_buf.clear();
        for obj in black_box(&corpus) {
            baseline_write_object(&mut before_buf, obj);
        }
        black_box(before_buf.len());
    }
    let dt_ser_before = t0.elapsed();

    let mut after_buf = Vec::new();
    let t1 = Instant::now();
    for _ in 0..iters_ser {
        after_buf.clear();
        for obj in black_box(&corpus) {
            write_object(&mut after_buf, obj);
        }
        black_box(after_buf.len());
    }
    let dt_ser_after = t1.elapsed();
    assert_eq!(after_buf, before_buf, "bench corpus write_object parity");

    // Bench 2: Large XRef Table Parse + 2,000 Object Lookups (BTreeMap vs Indexed XrefTable)
    let (large_pdf, xref_off) = build_large_table_pdf(500);
    let iters_xref = if cfg!(debug_assertions) { 5 } else { 300 };

    let t2 = Instant::now();
    let mut acc_before = 0usize;
    for _ in 0..iters_xref {
        let map = baseline_xref_table_parse(black_box(&large_pdf), xref_off);
        for id in 1u32..=1002 {
            if let Some((off, _)) = map.get(&id) {
                acc_before = acc_before.wrapping_add(*off);
            }
        }
    }
    black_box(acc_before);
    let dt_xref_before = t2.elapsed();

    let t3 = Instant::now();
    let mut acc_after = 0usize;
    for _ in 0..iters_xref {
        let ed = Editor::open(black_box(large_pdf.clone())).unwrap();
        acc_after = acc_after.wrapping_add(ed.page_count());
    }
    black_box(acc_after);
    let dt_xref_after = t3.elapsed();

    // Bench 3: SWAR Substring Search vs Naive `.windows().position()` (e.g. `repair()` / `endstream` scan)
    let mut hay = vec![b'A'; 512 * 1024];
    hay[512 * 1024 - 16..512 * 1024 - 7].copy_from_slice(b"endstream");
    let iters_find = if cfg!(debug_assertions) { 5 } else { 400 };
    let t4 = Instant::now();
    let mut f_before = 0usize;
    for _ in 0..iters_find {
        f_before += baseline_find(black_box(&hay), black_box(b"endstream")).unwrap();
    }
    black_box(f_before);
    let dt_find_before = t4.elapsed();

    // Build a PDF with missing `/Length` on a 512 KiB stream so `Editor::open` triggers SWAR `find("endstream")`!
    let mut stream_scan_pdf = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 /MediaBox [0 0 200 200] >>\nendobj\n3 0 obj\n<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>\nendobj\n".to_vec();
    let o4 = stream_scan_pdf.len();
    stream_scan_pdf.extend_from_slice(b"4 0 obj\n<< >>\nstream\n");
    stream_scan_pdf.extend_from_slice(&hay[..512 * 1024 - 16]);
    stream_scan_pdf.extend_from_slice(b"\nendstream\nendobj\n");
    // Corrupt startxref so `repair()` scans the entire 512 KiB buffer with SWAR `find("obj")` + `find("trailer")`!
    stream_scan_pdf.extend_from_slice(b"startxref\n1\n%%EOF\n");
    let _ = o4;
    let t5 = Instant::now();
    let mut f_after = 0usize;
    let iters_rep = if cfg!(debug_assertions) { 2 } else { 60 };
    for _ in 0..iters_rep {
        let ed = Editor::open(black_box(stream_scan_pdf.clone())).unwrap();
        f_after += ed.page_count();
    }
    black_box(f_after);
    let dt_rep_after = t5.elapsed();

    // Bench 4: Multi-page AcroForm `fields()` without `/P` on widgets (eliminating O(F * P * A))
    let form_pdf = build_form_without_parent_p(40, 10); // 40 pages, 400 fields
    let ed_form = Editor::open(form_pdf).unwrap();
    let iters_form = if cfg!(debug_assertions) { 2 } else { 20 };
    let t6 = Instant::now();
    let mut field_total = 0usize;
    for _ in 0..iters_form {
        field_total += black_box(ed_form.fields().unwrap()).len();
    }
    black_box(field_total);
    let dt_form_after = t6.elapsed();

    // Bench 5: Compressed XRef Stream + 20 Flate ObjStms open (reusable DecompressorOxide + SWAR PNG Up)
    let xstm_pdf = build_large_xref_stream_pdf(300, 15); // 20 compressed ObjStms + Flate PNG-Up XRef
    let iters_xstm = if cfg!(debug_assertions) { 2 } else { 50 };
    let t7 = Instant::now();
    let mut xstm_pages = 0usize;
    for _ in 0..iters_xstm {
        let ed = Editor::open(black_box(xstm_pdf.clone())).unwrap();
        xstm_pages += ed.page_count();
    }
    black_box(xstm_pages);
    let dt_xstm_after = t7.elapsed();

    // Bench 6: Heavy annotation creation + incremental save (Ink 2,000 pts + FreeText wrap + Note)
    let (base_pdf, _) = build_large_table_pdf(10);
    let iters_save = if cfg!(debug_assertions) { 2 } else { 80 };
    let big_stroke: Vec<(f64, f64)> = (0..2000)
        .map(|i| (10.0 + (i as f64) * 0.25, 20.0 + ((i * 7) % 100) as f64 * 0.5))
        .collect();
    let long_text = "The quick brown fox jumps over the lazy dog repeatedly in a wide PDF text annotation box. ".repeat(20);
    let t8 = Instant::now();
    let mut saved_bytes = 0usize;
    for _ in 0..iters_save {
        let mut ed = Editor::open(base_pdf.clone()).unwrap();
        ed.add_annotation(
            0,
            &NewAnnot {
                kind: AnnotKind::Ink {
                    strokes: vec![big_stroke.clone()],
                    width: 2.0,
                },
                style: AnnotStyle::default(),
            },
        )
        .unwrap();
        ed.add_annotation(
            0,
            &NewAnnot {
                kind: AnnotKind::FreeText {
                    rect: [20.0, 20.0, 400.0, 600.0],
                    text: long_text.clone(),
                    font_size: 11.0,
                },
                style: AnnotStyle::default(),
            },
        )
        .unwrap();
        ed.add_annotation(
            0,
            &NewAnnot {
                kind: AnnotKind::Note {
                    at: (100.0, 100.0),
                    icon: NoteIcon::Comment,
                },
                style: AnnotStyle::default(),
            },
        )
        .unwrap();
        saved_bytes += black_box(ed.save_incremental().unwrap()).len();
    }
    black_box(saved_bytes);
    let dt_save_after = t8.elapsed();

    let ser_speedup = dt_ser_before.as_secs_f64() / dt_ser_after.as_secs_f64().max(1e-12);
    let xref_per_iter_before_us = dt_xref_before.as_secs_f64() * 1e6 / iters_xref as f64;
    let xref_per_iter_after_us = dt_xref_after.as_secs_f64() * 1e6 / iters_xref as f64;
    let find_per_iter_before_us = dt_find_before.as_secs_f64() * 1e6 / iters_find as f64;
    let rep_per_iter_after_us = dt_rep_after.as_secs_f64() * 1e6 / iters_rep as f64;

    eprintln!(
        "\n=== vellum-edit BEFORE -> AFTER Benchmarks ===\n\
         1. COS write_object (400 streams x {iters_ser}): BEFORE={dt_ser_before:?} -> AFTER={dt_ser_after:?} ({ser_speedup:.2}x)\n\
         2. XRef table (1002 objs): baseline parse+BTreeMap={xref_per_iter_before_us:.1}us/iter | full Editor::open (parse+index+500-page tree)={xref_per_iter_after_us:.1}us/iter\n\
         3. 512 KiB scan: baseline windows().position()={find_per_iter_before_us:.1}us/iter | full SWAR repair(Editor::open)={rep_per_iter_after_us:.1}us/iter\n\
         4. 40-page 400-field AcroForm fields() (no /P): {dt_form_after:?} ({:.1}us/iter)\n\
         5. 300-page XRef stream + 20 Flate ObjStms open: {dt_xstm_after:?} ({:.1}us/iter)\n\
         6. 2000-pt Ink + FreeText wrap + incremental save: {dt_save_after:?} ({:.1}us/iter)",
        dt_form_after.as_secs_f64() * 1e6 / iters_form as f64,
        dt_xstm_after.as_secs_f64() * 1e6 / iters_xstm as f64,
        dt_save_after.as_secs_f64() * 1e6 / iters_save as f64,
    );
}
