// SPDX-License-Identifier: GPL-3.0-only
//! The forms check Vellum runs on a machine (`vellum --forms-selftest`, megawave 6 P10):
//! a form "enabled for Adobe Reader" is filled, given a signature field, signed and read
//! back, all in memory. It signs with the same P-256 test key and certificate as this
//! crate's tests: a test pair, not a secret, and it proves the path, not anyone's identity.

use crate::{cms, Editor, EditRights, Error, FieldValue};

const SCALAR: [u8; 32] = [
    0x15, 0xb6, 0xeb, 0x1d, 0x2f, 0xa7, 0xec, 0x84, 0xfc, 0x8d, 0x80, 0xef, 0x31, 0xbc, 0x5f, 0x6c,
    0x37, 0xdb, 0x2e, 0x88, 0x87, 0x94, 0x59, 0x32, 0xee, 0x00, 0xc7, 0x32, 0x2c, 0x42, 0xa7, 0xce,
];
const CERT: &[u8] = include_bytes!("../tests/fixtures/cms-test-cert.der");

/// What the forms check found; every count is what was read back from the saved file.
#[derive(Debug, Clone, PartialEq)]
pub struct FormsReport {
    pub fields: usize,
    pub filled: usize,
    pub usage_rights_removed: bool,
    pub original_kept: bool,
    pub signed: bool,
    pub signature_verifies: bool,
    pub bytes: usize,
}

/// A one-page form with a text field and a checkbox, carrying Reader usage rights.
fn reader_extended_form() -> Vec<u8> {
    let objects: [(u32, &str); 6] = [
        (1, "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R 5 0 R] >> /Perms << /UR3 6 0 R >> >>"),
        (2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"),
        (3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.303937007874 841.889763779528] /Annots [4 0 R 5 0 R] >>"),
        (4, "<< /Type /Annot /Subtype /Widget /T (name) /FT /Tx /Rect [72 700 300 724] /F 4 /P 3 0 R /DA (/Helv 12 Tf 0 g) >>"),
        (5, "<< /Type /Annot /Subtype /Widget /T (agree) /FT /Btn /Rect [72 660 90 678] /F 4 /P 3 0 R /AS /Off /AP << /N << /Yes 7 0 R /Off 7 0 R >> >> >>"),
        (6, "<< /Type /Sig /ByteRange [0 1 2 3] /Contents <0000> /Reference [<< /TransformMethod /UR3 >>] >>"),
    ];
    let mut out = b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut offs = [0usize; 8];
    for (n, body) in objects {
        offs[n as usize] = out.len();
        out.extend_from_slice(format!("{n} 0 obj\n{body}\nendobj\n").as_bytes());
    }
    offs[7] = out.len();
    out.extend_from_slice(b"7 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 18 18] /Length 0 >>\nstream\n\nendstream\nendobj\n");
    let x = out.len();
    out.extend_from_slice(b"xref\n0 8\n0000000000 65535 f \n");
    for o in &offs[1..] {
        out.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(format!("trailer\n<< /Size 8 /Root 1 0 R /ID [<5365784f53> <5365784f53>] >>\nstartxref\n{x}\n%%EOF\n").as_bytes());
    out
}

fn bad(what: &str) -> Error {
    Error::BadValue(format!("forms selftest: {what}"))
}

/// Fills, signs and reads back a Reader-extended form.
pub fn forms_selftest() -> Result<FormsReport, Error> {
    use p256::ecdsa::{signature::Signer, Signature, SigningKey};
    let original = reader_extended_form();
    let mut ed = Editor::open(original.clone())?;
    if ed.edit_rights()? != EditRights::Locked {
        return Err(bad("usage rights were not seen"));
    }
    let usage_rights_removed = ed.drop_usage_rights()?;
    ed.set_field("name", FieldValue::Text("SexOS forms check".into()))?;
    ed.set_field("agree", FieldValue::State("Yes".into()))?;
    ed.add_signature_field(0, "Signature", [72.0, 72.0, 252.0, 108.0])?;

    let key = SigningKey::from_slice(&SCALAR).map_err(|_| bad("test key"))?;
    let point = key.verifying_key().to_encoded_point(false).as_bytes().to_vec();
    let saved = ed.embed_detached_signature_with("Signature", 4096, |first, second| {
        cms::detached_p256_sha256(first, second, CERT, &point, |attrs| {
            let s: Signature = key.sign(attrs);
            Ok(s.to_der().as_bytes().to_vec())
        })
        .map_err(|e| bad(&format!("CMS {e:?}")))
    })?;

    let back = Editor::open(saved.clone())?;
    let fields = back.fields()?;
    let filled = fields
        .iter()
        .filter(|f| match f.name.as_str() {
            "name" => f.value == FieldValue::Text("SexOS forms check".into()),
            "agree" => f.value == FieldValue::State("Yes".into()),
            _ => false,
        })
        .count();
    let sig = back.signatures()?.into_iter().find(|s| s.field_name == "Signature");
    let signed = sig.as_ref().is_some_and(|s| s.signed && s.byte_range_well_formed);
    let signature_verifies = match sig.as_ref().map(|s| s.byte_range.as_slice()) {
        Some(&[(a0, a1), (b0, b1)]) if a0 == 0 && (b0 + b1) as usize == saved.len() => {
            let gap = &saved[a1 as usize..b0 as usize];
            let hex: Vec<u8> = gap.iter().copied().filter(u8::is_ascii_hexdigit).collect();
            let der: Vec<u8> = hex
                .chunks(2)
                .filter_map(|c| u8::from_str_radix(core::str::from_utf8(c).ok()?, 16).ok())
                .collect();
            cms::verify_detached_p256_sha256(&saved[..a1 as usize], &saved[b0 as usize..], &der).is_ok()
        }
        _ => false,
    };
    Ok(FormsReport {
        fields: fields.len(),
        filled,
        usage_rights_removed: usage_rights_removed && !back.has_usage_rights()?,
        original_kept: saved.starts_with(&original),
        signed,
        signature_verifies,
        bytes: saved.len(),
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_forms_selftest_passes_on_the_host() {
        let r = super::forms_selftest().unwrap();
        assert_eq!((r.fields, r.filled), (3, 2));
        assert!(r.usage_rights_removed && r.original_kept && r.signed && r.signature_verifies, "{r:?}");
    }
}
