// SPDX-License-Identifier: GPL-3.0-only
//! How Settings shows each shipped app on the Privacy page's "Network Access" card
//! (`sex_config::app_rights`): its name, monogram and colour, from the Spotlight
//! catalogue so the card matches the launcher.
use sex_pdx::spotlight::{LaunchTarget, CATALOG};

/// One app's face: the name people see, a two-letter monogram, its badge colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Face { pub name: &'static str, pub monogram: &'static str, pub rgb: u32 }

/// The program store name a launcher tile starts.
fn program_of(t: &LaunchTarget) -> Option<&'static str> {
    Some(match t {
        LaunchTarget::Program(n) => n,
        LaunchTarget::Browser => "kaleidoscope",
        LaunchTarget::Spindle => "spindle",
        LaunchTarget::Quil => "quil",
        LaunchTarget::PdGraph => "mesh",
        LaunchTarget::Files => "loom",
        LaunchTarget::Settings => "tatami",
        LaunchTarget::Audio => "qupid",
        _ => return None,
    })
}

/// Apps the launcher does not list yet.
const EXTRA: &[Face] = &[
    Face { name: "Stream Tube", monogram: "ST", rgb: 0x00E1_1D48 },
    Face { name: "Zebra", monogram: "Ze", rgb: 0x0052_525B },
];
const EXTRA_NAMES: &[&str] = &["streamtube", "zebra"];

pub fn face(program: &'static str) -> Face {
    if let Some(app) = CATALOG.iter().find(|a| program_of(&a.target) == Some(program)) {
        return Face { name: app.name, monogram: app.monogram, rgb: app.badge_rgb };
    }
    if let Some(i) = EXTRA_NAMES.iter().position(|n| *n == program) { return EXTRA[i]; }
    // Unlisted: its store name, a monogram from it, a colour from its letters.
    let rgb = program.bytes().fold(0x0081_1C5Bu32, |h, b| h.rotate_left(5) ^ b as u32) & 0x00BF_BFBF | 0x0030_3030;
    Face { name: program, monogram: program.get(..2).unwrap_or(program), rgb }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_listed_app_has_a_face() {
        for app in sex_config::app_rights::apps() {
            let f = face(app);
            assert!(!f.name.is_empty() && !f.monogram.is_empty(), "{app}");
        }
        assert_eq!(face("kaleidoscope").name, CATALOG.iter().find(|a| a.target == LaunchTarget::Browser).unwrap().name);
        assert_eq!(face("streamtube").name, "Stream Tube");
    }
}
