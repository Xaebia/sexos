// SPDX-License-Identifier: GPL-3.0-only
//! Theme tokens: the one source of every program's colours and sizes.
//!
//! Weft builds its `Theme` from these, and programs that draw their own pixels
//! (Files, Spreadeagle, Splicy...) read the same tokens through
//! `sex_graphics::theme` and `sex_app::settings::theme()`, so switching the theme in
//! Settings (`appearance.theme`, `appearance.accent`) changes them all together.
//!
//! Colours are `0xAARRGGBB`; solid ones have alpha `FF`. No heap.
#![no_std]

/// Light, dark or high contrast: `appearance.theme` 0, 1 and 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Mode { #[default] Light, Dark, HighContrast }

impl Mode {
    /// The mode for the `appearance.theme` setting's value.
    pub const fn from_setting(v: i32) -> Mode { match v { 1 => Mode::Dark, 2 => Mode::HighContrast, _ => Mode::Light } }
    pub const fn setting(self) -> i32 { match self { Mode::Light => 0, Mode::Dark => 1, Mode::HighContrast => 2 } }
    /// The names Settings shows and the settings file holds, in setting order.
    pub const NAMES: &'static [&'static str] = &["light", "dark", "high-contrast"];
}

/// SexOS pink, the default accent (`appearance.accent`).
pub const DEFAULT_ACCENT: u32 = 0xD6336C;

/// Four curated macOS Noir accent tints (`0..=3`), mapped to `accent_tint_idx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum NoirAccent {
    /// SexOS Crimson / Rose (`#F43F5E` / `#E11D48`) — Default Noir signature accent.
    #[default]
    Crimson = 0,
    /// Graphite / Silver (`#94A3B8` / `#CBD5E1`) — Pure monochrome pro Noir.
    Graphite = 1,
    /// Noir Lavender (`#A78BFA`) — Refined obsidian-lavender.
    Lavender = 2,
    /// Ice Cyan (`#38BDF8`) — Crisp studio accent.
    IceCyan = 3,
}

impl NoirAccent {
    /// All four curated Noir accent tints in `accent_tint_idx` order.
    pub const ALL: [NoirAccent; 4] = [
        NoirAccent::Crimson,
        NoirAccent::Graphite,
        NoirAccent::Lavender,
        NoirAccent::IceCyan,
    ];

    /// Maps an `accent_tint_idx` (wrapping cleanly across 0..=3) to [`NoirAccent`].
    pub const fn from_index(idx: u8) -> Self {
        match idx % 4 {
            0 => NoirAccent::Crimson,
            1 => NoirAccent::Graphite,
            2 => NoirAccent::Lavender,
            _ => NoirAccent::IceCyan,
        }
    }

    pub const fn index(self) -> u8 {
        self as u8
    }

    pub const fn name(self) -> &'static str {
        match self {
            NoirAccent::Crimson => "SexOS Crimson",
            NoirAccent::Graphite => "Graphite",
            NoirAccent::Lavender => "Noir Lavender",
            NoirAccent::IceCyan => "Ice Cyan",
        }
    }

    /// Primary vibrant highlight / rim / indicator accent (`0xAARRGGBB`).
    pub const fn primary(self) -> u32 {
        match self {
            NoirAccent::Crimson => solid(0xF4_3F5E),
            NoirAccent::Graphite => solid(0x94_A3B8),
            NoirAccent::Lavender => solid(0xA7_8BFA),
            NoirAccent::IceCyan => solid(0x38_BDF8),
        }
    }

    /// Solid button / pill fill accent (`0xAARRGGBB`) guaranteed WCAG-readable with [`Self::on_accent`].
    pub const fn fill(self) -> u32 {
        match self {
            NoirAccent::Crimson => solid(0xE1_1D48),
            NoirAccent::Graphite => solid(0x94_A3B8),
            NoirAccent::Lavender => solid(0xA7_8BFA),
            NoirAccent::IceCyan => solid(0x38_BDF8),
        }
    }

    /// Luminous specular / hover accent (`0xAARRGGBB`).
    pub const fn glow(self) -> u32 {
        match self {
            NoirAccent::Crimson => solid(0xFB_7185),
            NoirAccent::Graphite => solid(0xCB_D5E1),
            NoirAccent::Lavender => solid(0xC4_B5FD),
            NoirAccent::IceCyan => solid(0x7D_D3FC),
        }
    }

    /// High-contrast text ink drawn on top of [`Self::fill`] (`0xAARRGGBB`).
    pub const fn on_accent(self) -> u32 {
        match self {
            NoirAccent::Crimson => solid(0xFF_FFFF),
            NoirAccent::Graphite | NoirAccent::Lavender | NoirAccent::IceCyan => solid(0x0B_0D12),
        }
    }
}

/// Every colour and size a program's interface uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tokens {
    pub mode: Mode,
    /// The window background.
    pub window: u32,
    /// Raised surfaces: cards, menus, dialogs, tab strips, tiles.
    pub surface: u32,
    /// Text fields, list backgrounds, sunken areas.
    pub field: u32,
    /// Buttons at rest, and while hovered and pressed.
    pub control: u32,
    pub control_hover: u32,
    pub control_pressed: u32,
    pub border: u32,
    pub text: u32,
    pub text_dim: u32,
    pub text_disabled: u32,
    pub accent: u32,
    /// Text on the accent colour.
    pub on_accent: u32,
    /// Selected text and rows (translucent accent).
    pub selection: u32,
    pub focus: u32,
    pub danger: u32,
    pub on_danger: u32,
    pub shadow: u32,
    pub scrim: u32,
    /// Corner radius of controls and of cards/windows, in layout units.
    pub radius: u32,
    pub radius_large: u32,
    /// Body text size, in layout units.
    pub font_size: u32,
    /// The usual gap between controls, comfortable density.
    pub spacing: u32,
}

const fn solid(rgb: u32) -> u32 { 0xFF00_0000 | (rgb & 0xFF_FFFF) }
const fn alpha(c: u32, a: u32) -> u32 { (c & 0xFF_FFFF) | a << 24 }

/// `a` mixed toward `b` by `t` (0..1), alpha too.
pub fn mix(a: u32, b: u32, t: f32) -> u32 {
    let m = |s: u32| { let (x, y) = ((a >> s) & 0xFF, (b >> s) & 0xFF); ((x as f32 + (y as f32 - x as f32) * t + 0.5) as u32) << s };
    m(24) | m(16) | m(8) | m(0)
}

/// The icon set's source, for its `tint` lines (docs/BRAND.md, App colours).
static ICONS: &str = include_str!("../../../assets/icons/icons.txt");

/// App `name`'s own colour (`0xRRGGBB`), from its `tint NAME RRGGBB` line in
/// assets/icons/icons.txt: its icon tile, and the accent its windows use. `None` for
/// a program without one (it keeps the user's accent and a charcoal icon).
pub fn app_accent(name: &str) -> Option<u32> {
    ICONS.lines().find_map(|l| {
        let mut w = l.split_whitespace();
        if w.next()? != "tint" || w.next()? != name { return None; }
        u32::from_str_radix(w.next()?, 16).ok().filter(|c| *c <= 0xFF_FFFF)
    })
}

/// Every app colour: (app name, `0xRRGGBB`), in icons.txt order.
pub fn app_accents() -> impl Iterator<Item = (&'static str, u32)> {
    ICONS.lines().filter_map(|l| {
        let mut w = l.split_whitespace();
        if w.next()? != "tint" { return None; }
        let name = w.next()?;
        Some((name, u32::from_str_radix(w.next()?, 16).ok()?))
    })
}

/// The tokens for app `name` in `mode`: its own colour as the accent, or `accent`
/// (the user's) for a program without one.
pub fn app_tokens(mode: Mode, name: &str, accent: u32) -> Tokens { tokens(mode, app_accent(name).unwrap_or(accent)) }

/// Exact 256-entry sRGB byte (`0..=255`) to WCAG linear-light LUT (0-ULP match with
/// `v / 12.92` for `v <= 0.03928` and `libm::powf((v + 0.055) / 1.055, 2.4)` above).
const SRGB_TO_LINEAR: [f32; 256] = [
    0.0_f32, 0.000303527_f32, 0.000607054_f32, 0.000910581_f32,
    0.001214108_f32, 0.001517635_f32, 0.001821162_f32, 0.0021246888_f32,
    0.002428216_f32, 0.002731743_f32, 0.00303527_f32, 0.0033465356_f32,
    0.003676507_f32, 0.004024717_f32, 0.004391442_f32, 0.0047769533_f32,
    0.005181517_f32, 0.005605391_f32, 0.0060488326_f32, 0.006512091_f32,
    0.00699541_f32, 0.0074990317_f32, 0.008023192_f32, 0.008568125_f32,
    0.009134057_f32, 0.009721218_f32, 0.010329823_f32, 0.010960094_f32,
    0.011612244_f32, 0.012286487_f32, 0.012983031_f32, 0.013702081_f32,
    0.014443844_f32, 0.015208514_f32, 0.015996292_f32, 0.016807374_f32,
    0.017641952_f32, 0.018500218_f32, 0.019382361_f32, 0.020288564_f32,
    0.02121901_f32, 0.022173883_f32, 0.023153365_f32, 0.02415763_f32,
    0.025186857_f32, 0.026241222_f32, 0.027320892_f32, 0.028426038_f32,
    0.029556833_f32, 0.03071344_f32, 0.03189603_f32, 0.033104762_f32,
    0.034339808_f32, 0.035601314_f32, 0.036889445_f32, 0.038204364_f32,
    0.039546236_f32, 0.0409152_f32, 0.04231141_f32, 0.043735027_f32,
    0.045186203_f32, 0.046665084_f32, 0.048171822_f32, 0.049706563_f32,
    0.051269464_f32, 0.052860655_f32, 0.054480284_f32, 0.056128494_f32,
    0.057805434_f32, 0.05951124_f32, 0.06124607_f32, 0.06301004_f32,
    0.06480328_f32, 0.06662595_f32, 0.06847818_f32, 0.07036011_f32,
    0.07227186_f32, 0.07421358_f32, 0.07618539_f32, 0.07818743_f32,
    0.08021983_f32, 0.082282715_f32, 0.084376216_f32, 0.086500466_f32,
    0.088655606_f32, 0.090841725_f32, 0.09305898_f32, 0.095307484_f32,
    0.09758736_f32, 0.09989874_f32, 0.10224175_f32, 0.10461649_f32,
    0.10702311_f32, 0.10946172_f32, 0.111932434_f32, 0.11443538_f32,
    0.11697067_f32, 0.119538434_f32, 0.1221388_f32, 0.12477184_f32,
    0.1274377_f32, 0.13013649_f32, 0.13286833_f32, 0.13563335_f32,
    0.13843162_f32, 0.1412633_f32, 0.14412849_f32, 0.14702728_f32,
    0.1499598_f32, 0.15292616_f32, 0.15592647_f32, 0.15896086_f32,
    0.1620294_f32, 0.16513222_f32, 0.1682694_f32, 0.1714411_f32,
    0.17464739_f32, 0.17788841_f32, 0.18116423_f32, 0.18447497_f32,
    0.18782076_f32, 0.19120166_f32, 0.19461781_f32, 0.1980693_f32,
    0.20155624_f32, 0.20507872_f32, 0.20863685_f32, 0.21223073_f32,
    0.21586053_f32, 0.21952623_f32, 0.22322798_f32, 0.22696589_f32,
    0.23074007_f32, 0.23455065_f32, 0.23839766_f32, 0.2422812_f32,
    0.2462014_f32, 0.25015837_f32, 0.25415218_f32, 0.2581829_f32,
    0.26225072_f32, 0.26635566_f32, 0.27049786_f32, 0.27467737_f32,
    0.27889434_f32, 0.2831488_f32, 0.2874409_f32, 0.2917707_f32,
    0.29613832_f32, 0.30054384_f32, 0.30498737_f32, 0.30946898_f32,
    0.31398875_f32, 0.31854683_f32, 0.32314324_f32, 0.32777813_f32,
    0.33245158_f32, 0.33716366_f32, 0.34191445_f32, 0.34670407_f32,
    0.3515327_f32, 0.35640025_f32, 0.36130688_f32, 0.3662527_f32,
    0.37123775_f32, 0.37626222_f32, 0.3813261_f32, 0.38642952_f32,
    0.39157256_f32, 0.3967553_f32, 0.40197787_f32, 0.40724027_f32,
    0.4125427_f32, 0.41788515_f32, 0.42326772_f32, 0.42869055_f32,
    0.4341537_f32, 0.43965724_f32, 0.44520125_f32, 0.45078585_f32,
    0.45641106_f32, 0.46207705_f32, 0.46778384_f32, 0.47353154_f32,
    0.47932023_f32, 0.48514998_f32, 0.4910209_f32, 0.49693304_f32,
    0.5028866_f32, 0.50888145_f32, 0.5149178_f32, 0.5209957_f32,
    0.5271152_f32, 0.5332765_f32, 0.5394796_f32, 0.5457246_f32,
    0.5520115_f32, 0.5583405_f32, 0.56471163_f32, 0.5711249_f32,
    0.5775805_f32, 0.5840785_f32, 0.5906189_f32, 0.5972019_f32,
    0.6038274_f32, 0.6104956_f32, 0.61720663_f32, 0.6239605_f32,
    0.6307572_f32, 0.63759696_f32, 0.64447975_f32, 0.6514057_f32,
    0.6583749_f32, 0.66538733_f32, 0.6724432_f32, 0.67954254_f32,
    0.68668544_f32, 0.6938719_f32, 0.701102_f32, 0.70837593_f32,
    0.71569365_f32, 0.72305524_f32, 0.7304609_f32, 0.7379105_f32,
    0.74540436_f32, 0.7529423_f32, 0.76052463_f32, 0.7681513_f32,
    0.77582234_f32, 0.78353786_f32, 0.79129803_f32, 0.79910284_f32,
    0.80695236_f32, 0.81484663_f32, 0.82278585_f32, 0.83076996_f32,
    0.8387991_f32, 0.8468733_f32, 0.8549927_f32, 0.8631573_f32,
    0.8713672_f32, 0.87962234_f32, 0.8879232_f32, 0.89626944_f32,
    0.90466136_f32, 0.9130987_f32, 0.92158204_f32, 0.9301109_f32,
    0.9386859_f32, 0.9473066_f32, 0.9559735_f32, 0.9646863_f32,
    0.9734454_f32, 0.9822506_f32, 0.9911022_f32, 1.0_f32,
];

/// Relative luminance (WCAG), 0..1.
#[inline]
pub fn luminance(c: u32) -> f32 {
    0.2126 * SRGB_TO_LINEAR[((c >> 16) & 0xFF) as usize]
        + 0.7152 * SRGB_TO_LINEAR[((c >> 8) & 0xFF) as usize]
        + 0.0722 * SRGB_TO_LINEAR[(c & 0xFF) as usize]
}

/// WCAG contrast ratio between two colours (1..21).
pub fn contrast(a: u32, b: u32) -> f32 {
    let (x, y) = (luminance(a), luminance(b));
    (x.max(y) + 0.05) / (x.min(y) + 0.05)
}

/// The tokens for `mode` with accent `accent` (`0xRRGGBB`).
pub fn tokens(mode: Mode, accent: u32) -> Tokens {
    let accent = solid(accent);
    let (white, black) = (solid(0xFFFFFF), solid(0x000000));
    // Text on the accent: whichever of white or near-black reads better.
    let on = |c: u32| if contrast(c, white) >= contrast(c, solid(0x111111)) { white } else { solid(0x111111) };
    let sizes = |t: Tokens| Tokens { radius: 6, radius_large: 10, font_size: 14, spacing: 8, ..t };
    sizes(match mode {
        Mode::Light => Tokens {
            mode,
            window: solid(0xF6F5F7), surface: solid(0xFFFFFF), field: solid(0xFFFFFF),
            control: solid(0xEAE8EC), control_hover: solid(0xDFDCE2), control_pressed: solid(0xD2CED6),
            border: solid(0xCFCBD3),
            text: solid(0x1E1B22), text_dim: solid(0x5F5966), text_disabled: solid(0xA29CA8),
            accent, on_accent: on(accent), selection: alpha(accent, 0x40), focus: accent,
            danger: solid(0xC62828), on_danger: white,
            shadow: alpha(black, 0x30), scrim: alpha(black, 0x50),
            radius: 0, radius_large: 0, font_size: 0, spacing: 0,
        },
        Mode::Dark => {
            // macOS Noir Obsidian surfaces; a slightly brighter accent reads crisply on dark glass.
            let a = mix(accent, white, 0.12);
            Tokens {
                mode,
                window: solid(0x0B_0D12), surface: solid(0x13_161F), field: solid(0x08_0A0E),
                control: solid(0x1B_202C), control_hover: solid(0x23_2938), control_pressed: solid(0x2D_3546),
                border: solid(0x2A_3142),
                text: solid(0xF1_F5F9), text_dim: solid(0x94_A3B8), text_disabled: solid(0x64_748B),
                accent: a, on_accent: on(a), selection: alpha(a, 0x55), focus: a,
                danger: solid(0xFB_7185), on_danger: solid(0x0B_0D12),
                shadow: alpha(black, 0x80), scrim: alpha(black, 0x90),
                radius: 0, radius_large: 0, font_size: 0, spacing: 0,
            }
        }
        Mode::HighContrast => Tokens {
            mode,
            window: black, surface: black, field: black,
            control: black, control_hover: solid(0x1A1A1A), control_pressed: solid(0x333333),
            border: white,
            text: white, text_dim: white, text_disabled: solid(0x9E9E9E),
            accent: solid(0xFFE600), on_accent: black, selection: alpha(0xFFE600, 0x80), focus: solid(0x00FFFF),
            danger: solid(0xFF6E6E), on_danger: black,
            shadow: alpha(black, 0), scrim: alpha(black, 0xC0),
            radius: 0, radius_large: 0, font_size: 0, spacing: 0,
        },
    })
}

/// The tokens the two appearance settings describe.
pub fn from_settings(theme: i32, accent: i32) -> Tokens { tokens(Mode::from_setting(theme), accent as u32 & 0xFF_FFFF) }

/// macOS Noir Obsidian Glass palette tokens (`0xAARRGGBB`).
/// Deep layered obsidian materials (`#0B0D12` base, `#13161F` elevated, `#1B202C`
/// hover/inputs, `#2A3142` 1px top specular rim highlights) paired with the four
/// selectable [`NoirAccent`] tints.
pub mod noir {
    use super::solid;

    /// Core obsidian dark materials.
    pub const DARK_BASE: u32 = solid(0x0B_0D12);
    pub const DARK_PANEL: u32 = solid(0x10_131B);
    pub const DARK_SURFACE: u32 = solid(0x13_161F);
    pub const DARK_ELEVATED: u32 = solid(0x1B_202C);
    pub const DARK_HOVER: u32 = solid(0x23_2938);
    pub const DARK_WELL: u32 = solid(0x08_0A0E);
    pub const DARK_RIM: u32 = solid(0x2A_3142);
    pub const DARK_HAIRLINE: u32 = solid(0x22_2836);
    pub const DARK_SPECULAR: u32 = solid(0xE2_E8F0);
    pub const DARK_TEXT: u32 = solid(0xF1_F5F9);
    pub const DARK_SUBTEXT: u32 = solid(0x94_A3B8);
    pub const DARK_DISABLED: u32 = solid(0x64_748B);
    pub const DARK_DANGER: u32 = solid(0xFB_7185);

    /// SilkBar obsidian glass tokens (dark & light).
    pub const DARK_BAR_TOP: u32 = DARK_BASE;
    pub const DARK_BAR_BOTTOM: u32 = DARK_SURFACE;
    pub const DARK_PILL_FILL: u32 = DARK_ELEVATED;
    pub const DARK_PILL_RIM: u32 = DARK_RIM;

    pub const LIGHT_BAR_TOP: u32 = solid(0xF1_E8FF);
    pub const LIGHT_BAR_BOTTOM: u32 = solid(0xE4_D6FC);
    pub const LIGHT_SPECULAR: u32 = solid(0xFD_FAFF);
    pub const LIGHT_HAIRLINE: u32 = solid(0xA7_8BFA);
    pub const LIGHT_PILL_FILL: u32 = solid(0xFA_F6FF);
    pub const LIGHT_PILL_RIM: u32 = solid(0xB8_9CF8);
    pub const LIGHT_TEXT: u32 = solid(0x1E_162E);

    /// Default signature Noir accent (SexOS Crimson / Rose).
    pub const NOIR_ACCENT: u32 = solid(0xF4_3F5E);
    pub const NOIR_ACCENT_FILL: u32 = solid(0xE1_1D48);
    pub const NOIR_ACCENT_GLOW: u32 = solid(0xFB_7185);

    /// Frosted obsidian dropdowns & popovers.
    pub const DARK_MENU_BG: u32 = DARK_SURFACE;
    pub const DARK_MENU_RIM: u32 = DARK_RIM;
    pub const DARK_MENU_HOVER: u32 = DARK_ELEVATED;
    pub const DARK_MENU_DIVIDER: u32 = DARK_HAIRLINE;
    pub const DARK_MENU_SUBTEXT: u32 = DARK_SUBTEXT;
    pub const DARK_MENU_DANGER: u32 = DARK_DANGER;

    pub const LIGHT_MENU_BG: u32 = solid(0xF6_F6FA);
    pub const LIGHT_MENU_RIM: u32 = solid(0xC4_C9D6);
    pub const LIGHT_MENU_HOVER: u32 = solid(0xE8_EBF2);
    pub const LIGHT_MENU_DIVIDER: u32 = solid(0xDD_E1EC);
    pub const LIGHT_MENU_SUBTEXT: u32 = solid(0x46_4E61);
    pub const LIGHT_MENU_DANGER: u32 = solid(0xC2_185B);

    /// Frosted Spotlight Launcher tokens (dark & light).
    pub const DARK_SPOTLIGHT_INPUT: u32 = DARK_BASE;
    pub const DARK_SPOTLIGHT_TILE: u32 = DARK_SURFACE;
    pub const DARK_SPOTLIGHT_SELECTED: u32 = DARK_HOVER;
    pub const DARK_SPOTLIGHT_PILL: u32 = DARK_ELEVATED;
    pub const LIGHT_SPOTLIGHT_INPUT: u32 = solid(0xFF_FFFF);
    pub const LIGHT_SPOTLIGHT_TILE: u32 = solid(0xEF_F1F6);
    pub const LIGHT_SPOTLIGHT_SELECTED: u32 = solid(0xE2_E6F0);
    pub const LIGHT_SPOTLIGHT_PILL: u32 = solid(0xEB_EEF5);
    pub const PILL_ACTIVE_CRIMSON: u32 = NOIR_ACCENT_FILL;
    pub const ON_PILL_ACTIVE: u32 = solid(0xFF_FFFF);
}

/// Legacy Candy & Lavender namespace updated around macOS Noir Obsidian dark
/// surfaces so existing callers automatically inherit the unified Noir look.
pub mod candy_lavender {
    use super::noir;

    pub const DARK_BAR_TOP: u32 = noir::DARK_BAR_TOP;
    pub const DARK_BAR_BOTTOM: u32 = noir::DARK_BAR_BOTTOM;
    pub const DARK_SPECULAR: u32 = noir::DARK_SPECULAR;
    pub const DARK_HAIRLINE: u32 = noir::DARK_HAIRLINE;
    pub const DARK_PILL_FILL: u32 = noir::DARK_PILL_FILL;
    pub const DARK_PILL_RIM: u32 = noir::DARK_PILL_RIM;
    pub const DARK_TEXT: u32 = noir::DARK_TEXT;

    pub const LIGHT_BAR_TOP: u32 = noir::LIGHT_BAR_TOP;
    pub const LIGHT_BAR_BOTTOM: u32 = noir::LIGHT_BAR_BOTTOM;
    pub const LIGHT_SPECULAR: u32 = noir::LIGHT_SPECULAR;
    pub const LIGHT_HAIRLINE: u32 = noir::LIGHT_HAIRLINE;
    pub const LIGHT_PILL_FILL: u32 = noir::LIGHT_PILL_FILL;
    pub const LIGHT_PILL_RIM: u32 = noir::LIGHT_PILL_RIM;
    pub const LIGHT_TEXT: u32 = noir::LIGHT_TEXT;

    pub const ORCHID_ACCENT: u32 = noir::NOIR_ACCENT;
    pub const ORCHID_GLOW: u32 = noir::NOIR_ACCENT_GLOW;

    pub const DARK_MENU_BG: u32 = noir::DARK_MENU_BG;
    pub const DARK_MENU_RIM: u32 = noir::DARK_MENU_RIM;
    pub const DARK_MENU_HOVER: u32 = noir::DARK_MENU_HOVER;
    pub const DARK_MENU_DIVIDER: u32 = noir::DARK_MENU_DIVIDER;
    pub const DARK_MENU_SUBTEXT: u32 = noir::DARK_MENU_SUBTEXT;
    pub const DARK_MENU_DANGER: u32 = noir::DARK_MENU_DANGER;

    pub const LIGHT_MENU_BG: u32 = noir::LIGHT_MENU_BG;
    pub const LIGHT_MENU_RIM: u32 = noir::LIGHT_MENU_RIM;
    pub const LIGHT_MENU_HOVER: u32 = noir::LIGHT_MENU_HOVER;
    pub const LIGHT_MENU_DIVIDER: u32 = noir::LIGHT_MENU_DIVIDER;
    pub const LIGHT_MENU_SUBTEXT: u32 = noir::LIGHT_MENU_SUBTEXT;
    pub const LIGHT_MENU_DANGER: u32 = noir::LIGHT_MENU_DANGER;

    pub const DARK_SPOTLIGHT_INPUT: u32 = noir::DARK_SPOTLIGHT_INPUT;
    pub const DARK_SPOTLIGHT_TILE: u32 = noir::DARK_SPOTLIGHT_TILE;
    pub const DARK_SPOTLIGHT_SELECTED: u32 = noir::DARK_SPOTLIGHT_SELECTED;
    pub const DARK_SPOTLIGHT_PILL: u32 = noir::DARK_SPOTLIGHT_PILL;
    pub const LIGHT_SPOTLIGHT_INPUT: u32 = noir::LIGHT_SPOTLIGHT_INPUT;
    pub const LIGHT_SPOTLIGHT_TILE: u32 = noir::LIGHT_SPOTLIGHT_TILE;
    pub const LIGHT_SPOTLIGHT_SELECTED: u32 = noir::LIGHT_SPOTLIGHT_SELECTED;
    pub const LIGHT_SPOTLIGHT_PILL: u32 = noir::LIGHT_SPOTLIGHT_PILL;
    pub const ORCHID_PILL_ACTIVE: u32 = noir::PILL_ACTIVE_CRIMSON;
    pub const ON_ORCHID_ACTIVE: u32 = noir::ON_PILL_ACTIVE;
}

pub mod candy_ui;
pub mod noir_ui;
#[cfg(feature = "chrome")]
extern crate alloc;
#[cfg(feature = "chrome")]
pub mod noir_chrome;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn text_meets_wcag_in_every_mode() {
        for m in [Mode::Light, Mode::Dark, Mode::HighContrast] {
            let t = tokens(m, DEFAULT_ACCENT);
            assert!(contrast(t.text, t.window) >= 7.0, "{m:?}");
            assert!(contrast(t.text_dim, t.window) >= 4.5, "{m:?}");
            assert!(contrast(t.on_accent, t.accent) >= 4.5, "{m:?}");
            assert_eq!(Mode::from_setting(m.setting()), m);
        }
        assert_eq!(from_settings(1, 0x3584E4).mode, Mode::Dark);
        assert_eq!(from_settings(7, 0).mode, Mode::Light);
    }

    #[test]
    fn every_app_has_its_own_readable_colour() {
        let all: [(&str, u32); 64] = {
            let mut v = [("", 0u32); 64];
            for (i, t) in app_accents().enumerate() { v[i] = t; }
            v
        };
        let n = all.iter().take_while(|t| !t.0.is_empty()).count();
        assert!(n >= 20, "{n} app colours");
        for (i, (name, c)) in all[..n].iter().enumerate() {
            assert_eq!(app_accent(name), Some(*c));
            for (other, d) in &all[i + 1..n] { assert!(name != other && c != d, "{name} {other}"); }
            for m in [Mode::Light, Mode::Dark] {
                let t = app_tokens(m, name, DEFAULT_ACCENT);
                assert!(contrast(t.on_accent, t.accent) >= 4.5, "{name} {m:?}");
            }
        }
        assert_eq!(app_accent("nonesuch"), None);
        assert_eq!(app_tokens(Mode::Light, "nonesuch", 0x3584E4).accent, tokens(Mode::Light, 0x3584E4).accent);
    }

    #[test]
    fn candy_lavender_silkbar_meets_wcag_aa() {
        use candy_lavender::*;
        // Dark candy-lavender bar and frosted pill surfaces meet WCAG AAA (>= 7.0).
        assert!(contrast(DARK_TEXT, DARK_BAR_TOP) >= 7.0);
        assert!(contrast(DARK_TEXT, DARK_BAR_BOTTOM) >= 7.0);
        assert!(contrast(DARK_TEXT, DARK_PILL_FILL) >= 7.0);
        // Light candy-lavender bar and frosted pill surfaces meet WCAG AAA (>= 7.0).
        assert!(contrast(LIGHT_TEXT, LIGHT_BAR_TOP) >= 7.0);
        assert!(contrast(LIGHT_TEXT, LIGHT_BAR_BOTTOM) >= 7.0);
        assert!(contrast(LIGHT_TEXT, LIGHT_PILL_FILL) >= 7.0);
        // Frosted candy-lavender menu/popover surfaces meet WCAG AA/AAA.
        assert!(contrast(DARK_TEXT, DARK_MENU_BG) >= 7.0);
        assert!(contrast(DARK_TEXT, DARK_MENU_HOVER) >= 7.0);
        assert!(contrast(DARK_MENU_SUBTEXT, DARK_MENU_BG) >= 7.0);
        assert!(contrast(DARK_MENU_DANGER, DARK_MENU_BG) >= 4.5);
        assert!(contrast(LIGHT_TEXT, LIGHT_MENU_BG) >= 7.0);
        assert!(contrast(LIGHT_TEXT, LIGHT_MENU_HOVER) >= 7.0);
        assert!(contrast(LIGHT_MENU_SUBTEXT, LIGHT_MENU_BG) >= 7.0);
        assert!(contrast(LIGHT_MENU_DANGER, LIGHT_MENU_BG) >= 4.5);
        // Spotlight search input, tiles, and active category pill meet WCAG AA/AAA.
        assert!(contrast(DARK_TEXT, DARK_SPOTLIGHT_INPUT) >= 7.0);
        assert!(contrast(DARK_TEXT, DARK_SPOTLIGHT_TILE) >= 7.0);
        assert!(contrast(DARK_TEXT, DARK_SPOTLIGHT_SELECTED) >= 7.0);
        assert!(contrast(LIGHT_TEXT, LIGHT_SPOTLIGHT_INPUT) >= 7.0);
        assert!(contrast(LIGHT_TEXT, LIGHT_SPOTLIGHT_TILE) >= 7.0);
        assert!(contrast(LIGHT_TEXT, LIGHT_SPOTLIGHT_SELECTED) >= 7.0);
        assert!(contrast(ON_ORCHID_ACTIVE, ORCHID_PILL_ACTIVE) >= 4.5);
    }

    #[test]
    fn noir_tokens_and_accents_meet_wcag() {
        use noir::*;
        for tint in NoirAccent::ALL {
            assert!(contrast(tint.on_accent(), tint.fill()) >= 4.5, "{tint:?}");
            assert!(contrast(tint.primary(), DARK_BASE) >= 4.5, "{tint:?} primary on base");
            assert!(contrast(tint.primary(), DARK_SURFACE) >= 4.5, "{tint:?} primary on surface");
        }
        assert_eq!(NoirAccent::from_index(0), NoirAccent::Crimson);
        assert_eq!(NoirAccent::from_index(1), NoirAccent::Graphite);
        assert_eq!(NoirAccent::from_index(2), NoirAccent::Lavender);
        assert_eq!(NoirAccent::from_index(3), NoirAccent::IceCyan);
        assert_eq!(NoirAccent::from_index(4), NoirAccent::Crimson);
        assert!(contrast(DARK_TEXT, DARK_BASE) >= 7.0);
        assert!(contrast(DARK_SUBTEXT, DARK_SURFACE) >= 7.0);
    }
}
