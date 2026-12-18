// SPDX-License-Identifier: GPL-3.0-only
//! Writes the system font pack (`SXFP`, crates/sex-font/src/shared_pool.rs): Geist Sans,
//! Geist Mono, JetBrains Mono, and every face of the fallback stack (`stack::ALL`,
//! Chinese, Japanese and Korean as their UI cuts, `Face::pack_file`), one read-only copy
//! that the kernel maps into every program at boot (`sex_pdx::fonts`).
//!
//!   cargo run -p sex-font --example make_font_pack -- OUT [ASSETS_DIR]
use sex_font::shared_pool::{
    family_hash, pack_pool, required_pool_size, FontSpec, SharedFontPool, FAMILY_GEIST_MONO,
    FAMILY_GEIST_SANS, FAMILY_JETBRAINS_MONO,
};
use sex_font::stack::ALL;
use std::path::PathBuf;

/// Primary UI and terminal faces packed once into `fonts.pack` so `shared-pool-only`
/// processes resolve them zero-copy without embedding static TTF blobs.
const PRIMARY_FACES: &[(u64, u16, bool, &str)] = &[
    (FAMILY_GEIST_SANS, 400, false, "geist/Geist-Regular.ttf"),
    (FAMILY_GEIST_SANS, 500, false, "geist/Geist-Medium.ttf"),
    (FAMILY_GEIST_SANS, 600, false, "geist/Geist-SemiBold.ttf"),
    (FAMILY_GEIST_SANS, 700, false, "geist/Geist-Bold.ttf"),
    (FAMILY_GEIST_SANS, 400, true, "geist/Geist-Italic.ttf"),
    (FAMILY_GEIST_SANS, 700, true, "geist/Geist-BoldItalic.ttf"),
    (FAMILY_GEIST_MONO, 400, false, "geist/GeistMono-Regular.ttf"),
    (FAMILY_GEIST_MONO, 500, false, "geist/GeistMono-Medium.ttf"),
    (FAMILY_GEIST_MONO, 600, false, "geist/GeistMono-SemiBold.ttf"),
    (FAMILY_GEIST_MONO, 700, false, "geist/GeistMono-Bold.ttf"),
    (FAMILY_GEIST_MONO, 400, true, "geist/GeistMono-Italic.ttf"),
    (FAMILY_GEIST_MONO, 700, true, "geist/GeistMono-BoldItalic.ttf"),
    (FAMILY_JETBRAINS_MONO, 400, false, "jetbrains/JetBrainsMono-Regular.ttf"),
    (FAMILY_JETBRAINS_MONO, 700, false, "jetbrains/JetBrainsMono-Bold.ttf"),
    (FAMILY_JETBRAINS_MONO, 400, true, "jetbrains/JetBrainsMono-Italic.ttf"),
    (FAMILY_JETBRAINS_MONO, 700, true, "jetbrains/JetBrainsMono-BoldItalic.ttf"),
];

fn main() {
    let mut args = std::env::args().skip(1);
    let out = PathBuf::from(args.next().expect("usage: make_font_pack OUT [ASSETS_DIR]"));
    let assets = args.next().map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/fonts"));
    let mut files: Vec<(u64, u16, bool, Vec<u8>, String)> = Vec::new();
    for &(hash, weight, italic, file) in PRIMARY_FACES {
        files.push((
            hash,
            weight,
            italic,
            std::fs::read(assets.join(file)).unwrap_or_else(|e| panic!("{file}: {e}")),
            file.to_string(),
        ));
    }
    for face in ALL {
        let file = format!("noto/{}", face.pack_file());
        files.push((family_hash(face.family()), face.weight(), false, std::fs::read(assets.join(&file)).unwrap_or_else(|e| panic!("{file}: {e}")), file));
    }
    let specs: Vec<FontSpec> = files.iter().map(|(h, w, i, d, _)| FontSpec::with_hash(*h, *w, *i, d)).collect();
    let n = required_pool_size(&specs).expect("pool size");
    let mut buf = vec![0u8; n];
    pack_pool(&specs, &mut buf).expect("pack");
    SharedFontPool::from_bytes_verified(&buf).expect("the pack reads back");
    std::fs::write(&out, &buf).expect("write the pack");
    for (_, w, i, d, f) in &files { println!("{:>9}  {w}{}  {f}", d.len(), if *i { " italic" } else { "" }); }
    println!("{n} bytes, {} faces -> {}", files.len(), out.display());
}
