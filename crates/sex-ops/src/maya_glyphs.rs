// SPDX-License-Identifier: GPL-3.0-only
//! Authentic Dreamroot Maya day-sign SVG glyph paths & bar-and-dot colours.
//!
//! Sourced verbatim from `dreamroot_core::glyphs::SOURCE` (`sex_icons::maya::SOURCE`):
//! vector traces of the twenty Maya day-sign drawings by CJLL Wright
//! (Wikimedia Commons, CC BY 2.5; credit in `assets/maya/ATTRIBUTION.md`).
//! Each sign has two filled layers on the `0..24` grid: `back` (the seal-coloured
//! cartouche silhouette) and `ink` (the nonzero-fill drawing in `#1C1A1B`).

extern crate alloc;

use alloc::format;
use alloc::string::String;

use crate::webui::json_escape;

/// Raw traced Maya day-sign path data (`NN seal layer PATH`), identical to
/// `sex_icons::maya::SOURCE` / `dreamroot_core::glyphs::SOURCE`.
pub const SOURCE: &str = include_str!("maya_day_signs.txt");

/// Creative Commons attribution required when displaying the traced day signs.
pub const CREDIT: &str =
    "Maya day signs after drawings by CJLL Wright (Wikimedia Commons), CC BY 2.5";

/// Seal cartouche hex colour (`Red`, `White`, `Blue`, `Yellow` repeating) for seal `1..=20`.
pub const fn seal_colour_hex(seal: u8) -> &'static str {
    match seal % 4 {
        1 => "#D8453E",
        2 => "#F2EFE9",
        3 => "#3F6FD1",
        _ => "#F2C230",
    }
}

/// Returns `(back_path, ink_path)` on the `0..24` SVG viewBox for seal `1..=20`
/// (`1 = Imix / Dragon`, ..., `20 = Ajaw / Sun`).
pub fn sign(seal: u8) -> Option<(&'static str, &'static str)> {
    if !(1..=20).contains(&seal) {
        return None;
    }
    let mut back: Option<&'static str> = None;
    for line in SOURCE.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut it = trimmed.splitn(4, ' ');
        let (Some(n), Some(_name), Some(layer), Some(data)) =
            (it.next(), it.next(), it.next(), it.next())
        else {
            continue;
        };
        if n.parse::<u8>().ok() != Some(seal) {
            continue;
        }
        match layer {
            "back" => back = Some(data),
            "ink" => return back.map(|b| (b, data)),
            _ => {}
        }
    }
    None
}

/// Serialize all 20 seals as a compact JS array literal `[[colour,back,ink],...]`
/// for inline `<svg viewBox="0 0 24 24">` rendering in the WebUI under `STRICT_CSP`.
pub fn serialize_maya_signs_js() -> String {
    let mut out = String::from("[");
    for seal in 1..=20u8 {
        if seal > 1 {
            out.push(',');
        }
        let (back, ink) = sign(seal).unwrap_or(("", ""));
        out.push_str(&format!(
            "[\"{}\",\"{}\",\"{}\"]",
            seal_colour_hex(seal),
            json_escape(back),
            json_escape(ink)
        ));
    }
    out.push(']');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_twenty_maya_day_signs_present_and_valid() {
        for seal in 1..=20u8 {
            let (back, ink) = sign(seal).expect("missing Maya day sign");
            assert!(back.starts_with('M'), "seal {seal} back missing M cmd");
            assert!(ink.starts_with('M'), "seal {seal} ink missing M cmd");
            assert!(back.ends_with('Z'), "seal {seal} back missing Z cmd");
            assert!(ink.ends_with('Z'), "seal {seal} ink missing Z cmd");
        }
        assert!(sign(0).is_none());
        assert!(sign(21).is_none());
        let js = serialize_maya_signs_js();
        assert!(js.starts_with("[[\"#D8453E\",\"M"));
        assert!(js.ends_with("\"]]"));
    }
}
