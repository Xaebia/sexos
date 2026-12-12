//! Liquid Glass / SexOS Photoreal Hardware Faceplate & Panel Layout System.
//!
//! Pure `const` static descriptors with zero external dependencies and zero heap
//! allocations (`core`-only, `#![no_std]`-compatible), shared by Moan (`egui`/`wgpu`)
//! and SexOS (`UiIR`) to render every SYMP instrument and studio FX processor as a
//! tactile vintage hardware faceplate layered with modern Liquid Glass overlays.

/// 8-bit sRGBA color token for hardware faceplates, LEDs, and Liquid Glass tints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rgba {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba {
    /// Construct a color with explicit alpha.
    #[inline]
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// Construct an opaque color (`a = 255`).
    #[inline]
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    /// Convert to normalized `[r, g, b, a]` floats in `0.0..=1.0` for GPU shaders.
    #[inline]
    pub const fn to_f32_array(self) -> [f32; 4] {
        [
            self.r as f32 / 255.0,
            self.g as f32 / 255.0,
            self.b as f32 / 255.0,
            self.a as f32 / 255.0,
        ]
    }
}

/// Physical enclosure & faceplate material finish for a SYMP unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChassisMaterial {
    /// Classic walnut wood end-cheeks with matte black anodized aluminum faceplate.
    WalnutAndObsidian,
    /// SexOS Liquid Glass frosted translucent panel over brushed titanium.
    BrushedTitaniumGlass,
    /// 1983 Japanese warm cream-beige ABS with burgundy trim and brushed gold accents.
    CreamJapaneseAbs,
    /// Vintage studio amplifier & tine piano textured tolex with brushed chrome.
    TolexAndChrome,
    /// Brushed gunmetal rackmount steel with recessed VU/LED metering bays.
    StudioRackSteel,
    /// Deep crimson anodized metallic console faceplate.
    AnodizedCrimson,
    /// Deep sapphire/cobalt glass with cyan OLED meters.
    MidnightSapphire,
    /// Acoustic chamber bronze with warm spruce wood trim.
    WarmBronzeAcoustic,
}

/// Tactile control hardware style for knobs, faders, switches, and meters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KnobStyle {
    /// Fluted vintage bakelite skirted rotary knobs with white indicator stripe.
    FlutedVintageBakelite,
    /// Machined brushed champagne-gold aluminum rotary encoders.
    BrushedChampagneGold,
    /// Translucent frosted Liquid Glass rotary dials with specular rim.
    FrostedLiquidGlass,
    /// Matte encoders encircled by an illuminated cyan LED collar.
    IlluminatedCyanRing,
    /// Classic silver pointer-skirt rotary knobs.
    SilverDaviesPointer,
    /// Bat-handle chrome mini toggle switches.
    MiniToggleSwitch,
    /// Precision linear slide faders with recessed dust tracks.
    SlideFader,
    /// Illuminated analog moving-coil VU meter needles paired with stepped trims.
    VuMeterNeedle,
}

/// Primary hero visualization widget recessed into the faceplate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DisplayWidget {
    /// Glowing phosphor CRT waveform oscilloscope.
    PhosphorOscilloscope,
    /// Dual ADSR / modulation envelope curve display.
    DualEnvelopeCurve,
    /// 32-band real-time FFT spectrum analyzer.
    SpectrumAnalyzer32,
    /// Five-channel retro console APU activity & duty meter.
    ApuFiveChannelMeter,
    /// 2D/3D spatial XY radar and azimuth field plot.
    SpatialRadarXY,
    /// Warm backlit analog gain-reduction VU meter.
    GainReductionVu,
    /// Interactive filter frequency-response transfer curve.
    FilterResponseCurve,
    /// Animated dual magnetic tape reels and transport head bridge.
    TapeHeadReel,
    /// 16-step illuminated pattern sequencer matrix.
    StepSequencer16,
    /// Real-time granular cloud playhead & grain-density waveform.
    GrainCloudWaveform,
}

/// SexOS Liquid Glass translucency & optical elevation tokens for floating overlays.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiquidGlassStyle {
    /// Backdrop Gaussian blur radius in logical pixels.
    pub blur_radius_px: f32,
    /// Specular rim highlight intensity (`0.0..=1.0`).
    pub specular_alpha: f32,
    /// Hairline luminous border glow color.
    pub border_glow: Rgba,
    /// Frosted translucent glass surface tint.
    pub surface_tint: Rgba,
    /// Drop-shadow elevation depth in logical pixels.
    pub elevation_shadow: f32,
}

/// Complete declarative hardware faceplate & Liquid Glass skin for a SYMP unit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceplateTheme {
    /// Stable reverse-DNS identifier (e.g. `"org.symp.wave"` or `"org.symp.fx.gateverb"`).
    pub instrument_or_fx_id: &'static str,
    /// Trademark-free silk-screened faceplate title.
    pub display_title: &'static str,
    /// Silk-screened architectural subtitle.
    pub subtitle: &'static str,
    /// Primary physical chassis material.
    pub material: ChassisMaterial,
    /// Primary silkscreen / LED / highlight accent color.
    pub primary_accent: Rgba,
    /// Secondary indicator / meter / trim accent color.
    pub secondary_accent: Rgba,
    /// Base faceplate background color.
    pub faceplate_bg: Rgba,
    /// Whether walnut/spruce side end-cheeks are mounted to the enclosure.
    pub wood_cheeks: bool,
    /// Default rotary/fader/switch hardware cap style.
    pub knob_style: KnobStyle,
    /// Featured real-time hero telemetry display widget.
    pub hero_display: DisplayWidget,
    /// SexOS Liquid Glass overlay parameters.
    pub liquid_glass: LiquidGlassStyle,
    /// Reference logical faceplate width in pixels.
    pub width_px: u16,
    /// Reference logical faceplate height in pixels.
    pub height_px: u16,
}

impl FaceplateTheme {
    /// Returns `true` if this theme belongs to a studio FX processor (`org.symp.fx.*`).
    #[inline]
    pub const fn is_fx(&self) -> bool {
        let bytes = self.instrument_or_fx_id.as_bytes();
        let prefix = b"org.symp.fx.";
        if bytes.len() < prefix.len() {
            return false;
        }
        let mut i = 0;
        while i < prefix.len() {
            if bytes[i] != prefix[i] {
                return false;
            }
            i += 1;
        }
        true
    }
}

// ---------------------------------------------------------------------------
// Reusable Liquid Glass optical presets
// ---------------------------------------------------------------------------

const GLASS_OBSIDIAN_AMBER: LiquidGlassStyle = LiquidGlassStyle {
    blur_radius_px: 18.0,
    specular_alpha: 0.34,
    border_glow: Rgba::new(255, 196, 112, 96),
    surface_tint: Rgba::new(22, 20, 24, 148),
    elevation_shadow: 16.0,
};

const GLASS_TITANIUM_FROST: LiquidGlassStyle = LiquidGlassStyle {
    blur_radius_px: 26.0,
    specular_alpha: 0.52,
    border_glow: Rgba::new(210, 238, 255, 132),
    surface_tint: Rgba::new(224, 234, 244, 54),
    elevation_shadow: 20.0,
};

const GLASS_SAPPHIRE_CYAN: LiquidGlassStyle = LiquidGlassStyle {
    blur_radius_px: 24.0,
    specular_alpha: 0.46,
    border_glow: Rgba::new(72, 224, 255, 124),
    surface_tint: Rgba::new(14, 28, 54, 136),
    elevation_shadow: 18.0,
};

const GLASS_CREAM_RETRO: LiquidGlassStyle = LiquidGlassStyle {
    blur_radius_px: 14.0,
    specular_alpha: 0.38,
    border_glow: Rgba::new(216, 168, 92, 112),
    surface_tint: Rgba::new(244, 236, 220, 88),
    elevation_shadow: 12.0,
};

const GLASS_RACK_STEEL: LiquidGlassStyle = LiquidGlassStyle {
    blur_radius_px: 16.0,
    specular_alpha: 0.36,
    border_glow: Rgba::new(168, 192, 212, 96),
    surface_tint: Rgba::new(28, 32, 38, 142),
    elevation_shadow: 14.0,
};

const GLASS_CRIMSON_CONSOLE: LiquidGlassStyle = LiquidGlassStyle {
    blur_radius_px: 18.0,
    specular_alpha: 0.40,
    border_glow: Rgba::new(255, 118, 132, 116),
    surface_tint: Rgba::new(48, 14, 20, 138),
    elevation_shadow: 16.0,
};

const GLASS_WARM_BRONZE: LiquidGlassStyle = LiquidGlassStyle {
    blur_radius_px: 20.0,
    specular_alpha: 0.42,
    border_glow: Rgba::new(242, 204, 142, 118),
    surface_tint: Rgba::new(40, 28, 20, 128),
    elevation_shadow: 16.0,
};

const GLASS_TOLEX_CHROME: LiquidGlassStyle = LiquidGlassStyle {
    blur_radius_px: 16.0,
    specular_alpha: 0.44,
    border_glow: Rgba::new(220, 226, 234, 112),
    surface_tint: Rgba::new(26, 28, 32, 136),
    elevation_shadow: 14.0,
};

/// Complete catalog of bespoke vintage hardware + Liquid Glass faceplates for
/// all 39 SYMP instruments and 13 SYMP studio FX processors (52 total entries).
pub const SYMP_FACEPLATE_CATALOG: &[FaceplateTheme] = &[
    // =========================================================================
    // SYMP INSTRUMENTS (39)
    // =========================================================================
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.apex",
        display_title: "SYMP Apex",
        subtitle: "Flagship 8-Voice Hybrid Synthesizer",
        material: ChassisMaterial::BrushedTitaniumGlass,
        primary_accent: Rgba::rgb(72, 224, 255),
        secondary_accent: Rgba::rgb(255, 182, 92),
        faceplate_bg: Rgba::rgb(12, 20, 34),
        wood_cheeks: false,
        knob_style: KnobStyle::IlluminatedCyanRing,
        hero_display: DisplayWidget::SpectrumAnalyzer32,
        liquid_glass: GLASS_SAPPHIRE_CYAN,
        width_px: 1280,
        height_px: 740,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.wave",
        display_title: "SYMP Wave",
        subtitle: "Dual-Wavetable Spectral Synthesizer",
        material: ChassisMaterial::MidnightSapphire,
        primary_accent: Rgba::rgb(64, 224, 255),
        secondary_accent: Rgba::rgb(148, 124, 255),
        faceplate_bg: Rgba::rgb(14, 22, 40),
        wood_cheeks: false,
        knob_style: KnobStyle::IlluminatedCyanRing,
        hero_display: DisplayWidget::PhosphorOscilloscope,
        liquid_glass: GLASS_SAPPHIRE_CYAN,
        width_px: 1120,
        height_px: 680,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.riptide",
        display_title: "SYMP Riptide",
        subtitle: "Two-Scene Hybrid Synthesizer",
        material: ChassisMaterial::BrushedTitaniumGlass,
        primary_accent: Rgba::rgb(0, 214, 190),
        secondary_accent: Rgba::rgb(255, 122, 92),
        faceplate_bg: Rgba::rgb(10, 24, 30),
        wood_cheeks: false,
        knob_style: KnobStyle::FrostedLiquidGlass,
        hero_display: DisplayWidget::FilterResponseCurve,
        liquid_glass: GLASS_SAPPHIRE_CYAN,
        width_px: 1280,
        height_px: 720,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.halcyon",
        display_title: "SYMP Halcyon",
        subtitle: "Six-Voice Dual-DCO Polysynth & BBD Chorus",
        material: ChassisMaterial::StudioRackSteel,
        primary_accent: Rgba::rgb(46, 208, 188),
        secondary_accent: Rgba::rgb(246, 174, 72),
        faceplate_bg: Rgba::rgb(22, 26, 30),
        wood_cheeks: false,
        knob_style: KnobStyle::SlideFader,
        hero_display: DisplayWidget::DualEnvelopeCurve,
        liquid_glass: GLASS_RACK_STEEL,
        width_px: 1160,
        height_px: 640,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.freyja",
        display_title: "SYMP Freyja",
        subtitle: "Nordic Hybrid Vector Polysynth",
        material: ChassisMaterial::BrushedTitaniumGlass,
        primary_accent: Rgba::rgb(120, 228, 242),
        secondary_accent: Rgba::rgb(245, 198, 120),
        faceplate_bg: Rgba::rgb(34, 42, 52),
        wood_cheeks: false,
        knob_style: KnobStyle::FrostedLiquidGlass,
        hero_display: DisplayWidget::SpatialRadarXY,
        liquid_glass: GLASS_TITANIUM_FROST,
        width_px: 1140,
        height_px: 700,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.obx",
        display_title: "SYMP OB-X",
        subtitle: "Discrete Eight-Voice Analog Polysynth",
        material: ChassisMaterial::WalnutAndObsidian,
        primary_accent: Rgba::rgb(66, 174, 255),
        secondary_accent: Rgba::rgb(242, 244, 248),
        faceplate_bg: Rgba::rgb(18, 20, 24),
        wood_cheeks: true,
        knob_style: KnobStyle::SilverDaviesPointer,
        hero_display: DisplayWidget::FilterResponseCurve,
        liquid_glass: GLASS_OBSIDIAN_AMBER,
        width_px: 1160,
        height_px: 640,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.poly60",
        display_title: "SYMP Poly-60",
        subtitle: "Six-Voice DCO Polysynth & BBD Chorus",
        material: ChassisMaterial::WalnutAndObsidian,
        primary_accent: Rgba::rgb(232, 92, 68),
        secondary_accent: Rgba::rgb(78, 178, 228),
        faceplate_bg: Rgba::rgb(26, 28, 34),
        wood_cheeks: true,
        knob_style: KnobStyle::SlideFader,
        hero_display: DisplayWidget::DualEnvelopeCurve,
        liquid_glass: GLASS_OBSIDIAN_AMBER,
        width_px: 1120,
        height_px: 620,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.monod",
        display_title: "SYMP Mono-D",
        subtitle: "Triple-Oscillator Ladder Monosynth",
        material: ChassisMaterial::WalnutAndObsidian,
        primary_accent: Rgba::rgb(246, 184, 72),
        secondary_accent: Rgba::rgb(236, 92, 62),
        faceplate_bg: Rgba::rgb(20, 19, 18),
        wood_cheeks: true,
        knob_style: KnobStyle::FlutedVintageBakelite,
        hero_display: DisplayWidget::PhosphorOscilloscope,
        liquid_glass: GLASS_OBSIDIAN_AMBER,
        width_px: 1080,
        height_px: 640,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.poly5",
        display_title: "SYMP Poly-5",
        subtitle: "Five-Voice Poly-Mod Analog Synthesizer",
        material: ChassisMaterial::WalnutAndObsidian,
        primary_accent: Rgba::rgb(236, 152, 64),
        secondary_accent: Rgba::rgb(244, 232, 206),
        faceplate_bg: Rgba::rgb(22, 21, 20),
        wood_cheeks: true,
        knob_style: KnobStyle::FlutedVintageBakelite,
        hero_display: DisplayWidget::DualEnvelopeCurve,
        liquid_glass: GLASS_OBSIDIAN_AMBER,
        width_px: 1140,
        height_px: 640,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.tine",
        display_title: "SYMP Tine",
        subtitle: "Electro-Mechanical Tine Electric Piano",
        material: ChassisMaterial::TolexAndChrome,
        primary_accent: Rgba::rgb(232, 196, 126),
        secondary_accent: Rgba::rgb(192, 204, 216),
        faceplate_bg: Rgba::rgb(24, 25, 28),
        wood_cheeks: false,
        knob_style: KnobStyle::BrushedChampagneGold,
        hero_display: DisplayWidget::PhosphorOscilloscope,
        liquid_glass: GLASS_TOLEX_CHROME,
        width_px: 1080,
        height_px: 580,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.grand",
        display_title: "SYMP Grand",
        subtitle: "Concert Acoustic Grand Piano",
        material: ChassisMaterial::WarmBronzeAcoustic,
        primary_accent: Rgba::rgb(236, 198, 128),
        secondary_accent: Rgba::rgb(186, 146, 94),
        faceplate_bg: Rgba::rgb(30, 22, 18),
        wood_cheeks: true,
        knob_style: KnobStyle::BrushedChampagneGold,
        hero_display: DisplayWidget::SpectrumAnalyzer32,
        liquid_glass: GLASS_WARM_BRONZE,
        width_px: 1120,
        height_px: 620,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.guitar",
        display_title: "SYMP Guitar",
        subtitle: "Physical-Modeled Plucked String Guitar",
        material: ChassisMaterial::WarmBronzeAcoustic,
        primary_accent: Rgba::rgb(228, 174, 102),
        secondary_accent: Rgba::rgb(154, 206, 158),
        faceplate_bg: Rgba::rgb(34, 25, 19),
        wood_cheeks: true,
        knob_style: KnobStyle::BrushedChampagneGold,
        hero_display: DisplayWidget::SpectrumAnalyzer32,
        liquid_glass: GLASS_WARM_BRONZE,
        width_px: 1060,
        height_px: 580,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.bass",
        display_title: "SYMP Bass",
        subtitle: "Electric & Upright Bass Physical Engine",
        material: ChassisMaterial::TolexAndChrome,
        primary_accent: Rgba::rgb(242, 162, 68),
        secondary_accent: Rgba::rgb(176, 188, 202),
        faceplate_bg: Rgba::rgb(22, 24, 28),
        wood_cheeks: false,
        knob_style: KnobStyle::FlutedVintageBakelite,
        hero_display: DisplayWidget::SpectrumAnalyzer32,
        liquid_glass: GLASS_TOLEX_CHROME,
        width_px: 1040,
        height_px: 580,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fm6",
        display_title: "SYMP FM-6",
        subtitle: "Six-Operator Phase Modulation Synthesizer",
        material: ChassisMaterial::StudioRackSteel,
        primary_accent: Rgba::rgb(74, 218, 168),
        secondary_accent: Rgba::rgb(184, 128, 240),
        faceplate_bg: Rgba::rgb(28, 30, 34),
        wood_cheeks: false,
        knob_style: KnobStyle::IlluminatedCyanRing,
        hero_display: DisplayWidget::DualEnvelopeCurve,
        liquid_glass: GLASS_RACK_STEEL,
        width_px: 1120,
        height_px: 640,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.drums",
        display_title: "SYMP Drums",
        subtitle: "Hybrid Analog & Physical Drum Console",
        material: ChassisMaterial::StudioRackSteel,
        primary_accent: Rgba::rgb(248, 122, 54),
        secondary_accent: Rgba::rgb(248, 208, 72),
        faceplate_bg: Rgba::rgb(26, 28, 32),
        wood_cheeks: false,
        knob_style: KnobStyle::FlutedVintageBakelite,
        hero_display: DisplayWidget::StepSequencer16,
        liquid_glass: GLASS_RACK_STEEL,
        width_px: 1160,
        height_px: 680,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.cloud",
        display_title: "SYMP Cloud",
        subtitle: "Spectral Granular Texture Instrument",
        material: ChassisMaterial::BrushedTitaniumGlass,
        primary_accent: Rgba::rgb(138, 214, 255),
        secondary_accent: Rgba::rgb(214, 168, 255),
        faceplate_bg: Rgba::rgb(30, 38, 48),
        wood_cheeks: false,
        knob_style: KnobStyle::FrostedLiquidGlass,
        hero_display: DisplayWidget::GrainCloudWaveform,
        liquid_glass: GLASS_TITANIUM_FROST,
        width_px: 1120,
        height_px: 660,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.world",
        display_title: "SYMP World",
        subtitle: "Modal Acoustic & World Percussion Engine",
        material: ChassisMaterial::WarmBronzeAcoustic,
        primary_accent: Rgba::rgb(238, 178, 92),
        secondary_accent: Rgba::rgb(96, 198, 172),
        faceplate_bg: Rgba::rgb(36, 26, 20),
        wood_cheeks: true,
        knob_style: KnobStyle::BrushedChampagneGold,
        hero_display: DisplayWidget::SpectrumAnalyzer32,
        liquid_glass: GLASS_WARM_BRONZE,
        width_px: 1080,
        height_px: 620,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.trombone",
        display_title: "SYMP Trombone",
        subtitle: "Waveguide Slide Brass Instrument",
        material: ChassisMaterial::WarmBronzeAcoustic,
        primary_accent: Rgba::rgb(242, 194, 96),
        secondary_accent: Rgba::rgb(198, 134, 68),
        faceplate_bg: Rgba::rgb(32, 24, 18),
        wood_cheeks: false,
        knob_style: KnobStyle::BrushedChampagneGold,
        hero_display: DisplayWidget::FilterResponseCurve,
        liquid_glass: GLASS_WARM_BRONZE,
        width_px: 1040,
        height_px: 580,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.trumpet",
        display_title: "SYMP Trumpet",
        subtitle: "Waveguide Valve Brass Instrument",
        material: ChassisMaterial::WarmBronzeAcoustic,
        primary_accent: Rgba::rgb(252, 210, 108),
        secondary_accent: Rgba::rgb(214, 152, 74),
        faceplate_bg: Rgba::rgb(34, 26, 18),
        wood_cheeks: false,
        knob_style: KnobStyle::BrushedChampagneGold,
        hero_display: DisplayWidget::FilterResponseCurve,
        liquid_glass: GLASS_WARM_BRONZE,
        width_px: 1040,
        height_px: 580,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.sax",
        display_title: "SYMP Sax",
        subtitle: "Conical-Bore Single-Reed Woodwind",
        material: ChassisMaterial::WarmBronzeAcoustic,
        primary_accent: Rgba::rgb(240, 184, 86),
        secondary_accent: Rgba::rgb(138, 182, 214),
        faceplate_bg: Rgba::rgb(30, 23, 18),
        wood_cheeks: false,
        knob_style: KnobStyle::BrushedChampagneGold,
        hero_display: DisplayWidget::SpectrumAnalyzer32,
        liquid_glass: GLASS_WARM_BRONZE,
        width_px: 1040,
        height_px: 580,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.strings",
        display_title: "SYMP Strings",
        subtitle: "Bowed Waveguide String Ensemble",
        material: ChassisMaterial::WarmBronzeAcoustic,
        primary_accent: Rgba::rgb(232, 186, 124),
        secondary_accent: Rgba::rgb(174, 114, 86),
        faceplate_bg: Rgba::rgb(34, 22, 18),
        wood_cheeks: true,
        knob_style: KnobStyle::BrushedChampagneGold,
        hero_display: DisplayWidget::PhosphorOscilloscope,
        liquid_glass: GLASS_WARM_BRONZE,
        width_px: 1100,
        height_px: 620,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.acoustic_v2",
        display_title: "SYMP Acoustic V2",
        subtitle: "High-Resolution Resonant Body Engine",
        material: ChassisMaterial::WarmBronzeAcoustic,
        primary_accent: Rgba::rgb(244, 206, 140),
        secondary_accent: Rgba::rgb(122, 216, 230),
        faceplate_bg: Rgba::rgb(32, 25, 22),
        wood_cheeks: true,
        knob_style: KnobStyle::FrostedLiquidGlass,
        hero_display: DisplayWidget::SpectrumAnalyzer32,
        liquid_glass: GLASS_WARM_BRONZE,
        width_px: 1140,
        height_px: 660,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.band",
        display_title: "SYMP Band",
        subtitle: "Multi-Timbral Ensemble Arranger",
        material: ChassisMaterial::TolexAndChrome,
        primary_accent: Rgba::rgb(240, 192, 108),
        secondary_accent: Rgba::rgb(104, 198, 228),
        faceplate_bg: Rgba::rgb(26, 28, 32),
        wood_cheeks: true,
        knob_style: KnobStyle::SlideFader,
        hero_display: DisplayWidget::SpectrumAnalyzer32,
        liquid_glass: GLASS_TOLEX_CHROME,
        width_px: 1180,
        height_px: 680,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.chipbox",
        display_title: "SYMP ChipBox",
        subtitle: "Handheld Four-Channel Chiptune Engine",
        material: ChassisMaterial::CreamJapaneseAbs,
        primary_accent: Rgba::rgb(152, 42, 82),
        secondary_accent: Rgba::rgb(112, 148, 72),
        faceplate_bg: Rgba::rgb(228, 222, 208),
        wood_cheeks: false,
        knob_style: KnobStyle::MiniToggleSwitch,
        hero_display: DisplayWidget::ApuFiveChannelMeter,
        liquid_glass: GLASS_CREAM_RETRO,
        width_px: 980,
        height_px: 600,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fm4",
        display_title: "SYMP FM-4",
        subtitle: "Four-Operator 16-Bit Arcade FM Synth",
        material: ChassisMaterial::StudioRackSteel,
        primary_accent: Rgba::rgb(78, 184, 255),
        secondary_accent: Rgba::rgb(242, 112, 74),
        faceplate_bg: Rgba::rgb(24, 26, 30),
        wood_cheeks: false,
        knob_style: KnobStyle::MiniToggleSwitch,
        hero_display: DisplayWidget::PhosphorOscilloscope,
        liquid_glass: GLASS_RACK_STEEL,
        width_px: 1060,
        height_px: 620,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fami8",
        display_title: "SYMP Fami-8",
        subtitle: "1983 Five-Channel 8-Bit Console APU",
        material: ChassisMaterial::CreamJapaneseAbs,
        primary_accent: Rgba::rgb(142, 28, 44),
        secondary_accent: Rgba::rgb(212, 172, 88),
        faceplate_bg: Rgba::rgb(236, 228, 212),
        wood_cheeks: false,
        knob_style: KnobStyle::MiniToggleSwitch,
        hero_display: DisplayWidget::ApuFiveChannelMeter,
        liquid_glass: GLASS_CREAM_RETRO,
        width_px: 1020,
        height_px: 600,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.offworld",
        display_title: "SYMP Horizon",
        subtitle: "Cinematic Dystopian Brass & Pad Synth",
        material: ChassisMaterial::MidnightSapphire,
        primary_accent: Rgba::rgb(248, 148, 68),
        secondary_accent: Rgba::rgb(76, 212, 232),
        faceplate_bg: Rgba::rgb(16, 22, 36),
        wood_cheeks: true,
        knob_style: KnobStyle::SlideFader,
        hero_display: DisplayWidget::DualEnvelopeCurve,
        liquid_glass: GLASS_SAPPHIRE_CYAN,
        width_px: 1160,
        height_px: 680,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.muse8",
        display_title: "SYMP Dualis",
        subtitle: "Bi-Timbral Eight-Voice Analog Flagship",
        material: ChassisMaterial::WalnutAndObsidian,
        primary_accent: Rgba::rgb(244, 178, 76),
        secondary_accent: Rgba::rgb(112, 206, 232),
        faceplate_bg: Rgba::rgb(20, 21, 24),
        wood_cheeks: true,
        knob_style: KnobStyle::SilverDaviesPointer,
        hero_display: DisplayWidget::DualEnvelopeCurve,
        liquid_glass: GLASS_OBSIDIAN_AMBER,
        width_px: 1180,
        height_px: 680,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.sub37",
        display_title: "SYMP Monolith 37",
        subtitle: "Paraphonic Dual-Oscillator Sub Bass",
        material: ChassisMaterial::WalnutAndObsidian,
        primary_accent: Rgba::rgb(242, 134, 58),
        secondary_accent: Rgba::rgb(236, 214, 168),
        faceplate_bg: Rgba::rgb(19, 19, 21),
        wood_cheeks: true,
        knob_style: KnobStyle::FlutedVintageBakelite,
        hero_display: DisplayWidget::FilterResponseCurve,
        liquid_glass: GLASS_OBSIDIAN_AMBER,
        width_px: 1080,
        height_px: 640,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.supersaw98",
        display_title: "SYMP SuperSaw-98",
        subtitle: "Seven-Voice Detuned Trance Lead Engine",
        material: ChassisMaterial::MidnightSapphire,
        primary_accent: Rgba::rgb(68, 176, 255),
        secondary_accent: Rgba::rgb(255, 92, 168),
        faceplate_bg: Rgba::rgb(16, 26, 48),
        wood_cheeks: false,
        knob_style: KnobStyle::SlideFader,
        hero_display: DisplayWidget::SpectrumAnalyzer32,
        liquid_glass: GLASS_SAPPHIRE_CYAN,
        width_px: 1120,
        height_px: 640,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.binaural_g",
        display_title: "SYMP Binaura",
        subtitle: "3D Binaural Harmonic Soundscape Synth",
        material: ChassisMaterial::BrushedTitaniumGlass,
        primary_accent: Rgba::rgb(108, 232, 224),
        secondary_accent: Rgba::rgb(172, 184, 255),
        faceplate_bg: Rgba::rgb(28, 36, 46),
        wood_cheeks: false,
        knob_style: KnobStyle::FrostedLiquidGlass,
        hero_display: DisplayWidget::SpatialRadarXY,
        liquid_glass: GLASS_TITANIUM_FROST,
        width_px: 1120,
        height_px: 660,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.acid101",
        display_title: "SYMP Acidic",
        subtitle: "Diode-Filter Bassline & 16-Step Sequencer",
        material: ChassisMaterial::StudioRackSteel,
        primary_accent: Rgba::rgb(232, 218, 64),
        secondary_accent: Rgba::rgb(242, 86, 68),
        faceplate_bg: Rgba::rgb(46, 50, 56),
        wood_cheeks: false,
        knob_style: KnobStyle::SilverDaviesPointer,
        hero_display: DisplayWidget::StepSequencer16,
        liquid_glass: GLASS_RACK_STEEL,
        width_px: 1040,
        height_px: 580,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.void_drone",
        display_title: "SYMP Void Drone",
        subtitle: "Sub-Harmonic Dark Ambient Generator",
        material: ChassisMaterial::MidnightSapphire,
        primary_accent: Rgba::rgb(132, 112, 255),
        secondary_accent: Rgba::rgb(64, 208, 228),
        faceplate_bg: Rgba::rgb(12, 14, 26),
        wood_cheeks: false,
        knob_style: KnobStyle::FrostedLiquidGlass,
        hero_display: DisplayWidget::SpectrumAnalyzer32,
        liquid_glass: GLASS_SAPPHIRE_CYAN,
        width_px: 1100,
        height_px: 640,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.grain_piano",
        display_title: "SYMP Grain Piano",
        subtitle: "Micro-Sampled Granular Felt Piano",
        material: ChassisMaterial::BrushedTitaniumGlass,
        primary_accent: Rgba::rgb(234, 206, 158),
        secondary_accent: Rgba::rgb(142, 212, 238),
        faceplate_bg: Rgba::rgb(34, 38, 44),
        wood_cheeks: true,
        knob_style: KnobStyle::FrostedLiquidGlass,
        hero_display: DisplayWidget::GrainCloudWaveform,
        liquid_glass: GLASS_TITANIUM_FROST,
        width_px: 1120,
        height_px: 640,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.monsoon",
        display_title: "SYMP Mist",
        subtitle: "Spectral Freeze & Atmospheric Resonator",
        material: ChassisMaterial::MidnightSapphire,
        primary_accent: Rgba::rgb(78, 224, 242),
        secondary_accent: Rgba::rgb(116, 168, 255),
        faceplate_bg: Rgba::rgb(14, 24, 42),
        wood_cheeks: false,
        knob_style: KnobStyle::IlluminatedCyanRing,
        hero_display: DisplayWidget::GrainCloudWaveform,
        liquid_glass: GLASS_SAPPHIRE_CYAN,
        width_px: 1100,
        height_px: 640,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.chord_run",
        display_title: "SYMP Chord Run",
        subtitle: "Harmonic Arpeggiator & Chord Memory Synth",
        material: ChassisMaterial::AnodizedCrimson,
        primary_accent: Rgba::rgb(255, 198, 108),
        secondary_accent: Rgba::rgb(104, 226, 248),
        faceplate_bg: Rgba::rgb(52, 18, 26),
        wood_cheeks: false,
        knob_style: KnobStyle::IlluminatedCyanRing,
        hero_display: DisplayWidget::StepSequencer16,
        liquid_glass: GLASS_CRIMSON_CONSOLE,
        width_px: 1080,
        height_px: 620,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.digital990",
        display_title: "SYMP Crystal-4",
        subtitle: "Linear-Arithmetic Hybrid PCM Rack Synth",
        material: ChassisMaterial::StudioRackSteel,
        primary_accent: Rgba::rgb(82, 232, 196),
        secondary_accent: Rgba::rgb(246, 174, 72),
        faceplate_bg: Rgba::rgb(28, 32, 38),
        wood_cheeks: false,
        knob_style: KnobStyle::IlluminatedCyanRing,
        hero_display: DisplayWidget::SpectrumAnalyzer32,
        liquid_glass: GLASS_RACK_STEEL,
        width_px: 1080,
        height_px: 560,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.steam_perc",
        display_title: "SYMP Steam Perc",
        subtitle: "Industrial Physical-Modeled Percussion",
        material: ChassisMaterial::AnodizedCrimson,
        primary_accent: Rgba::rgb(248, 162, 82),
        secondary_accent: Rgba::rgb(224, 206, 182),
        faceplate_bg: Rgba::rgb(46, 18, 22),
        wood_cheeks: false,
        knob_style: KnobStyle::FlutedVintageBakelite,
        hero_display: DisplayWidget::StepSequencer16,
        liquid_glass: GLASS_CRIMSON_CONSOLE,
        width_px: 1080,
        height_px: 640,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.chaos_drums",
        display_title: "SYMP Chaos Drums",
        subtitle: "Stochastic Polyrhythmic Drum Synthesizer",
        material: ChassisMaterial::AnodizedCrimson,
        primary_accent: Rgba::rgb(255, 114, 92),
        secondary_accent: Rgba::rgb(255, 218, 92),
        faceplate_bg: Rgba::rgb(54, 16, 24),
        wood_cheeks: false,
        knob_style: KnobStyle::MiniToggleSwitch,
        hero_display: DisplayWidget::StepSequencer16,
        liquid_glass: GLASS_CRIMSON_CONSOLE,
        width_px: 1120,
        height_px: 660,
    },
    // =========================================================================
    // SYMP STUDIO FX (13)
    // =========================================================================
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fx.gateverb",
        display_title: "SYMP GateVerb",
        subtitle: "1980s Non-Linear Gated Drum Reverb",
        material: ChassisMaterial::StudioRackSteel,
        primary_accent: Rgba::rgb(255, 138, 72),
        secondary_accent: Rgba::rgb(96, 218, 242),
        faceplate_bg: Rgba::rgb(30, 34, 40),
        wood_cheeks: false,
        knob_style: KnobStyle::SilverDaviesPointer,
        hero_display: DisplayWidget::DualEnvelopeCurve,
        liquid_glass: GLASS_RACK_STEEL,
        width_px: 920,
        height_px: 420,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fx.swirl",
        display_title: "SYMP Swirl",
        subtitle: "Analog BBD Phaser, Flanger & Ensemble",
        material: ChassisMaterial::AnodizedCrimson,
        primary_accent: Rgba::rgb(255, 188, 112),
        secondary_accent: Rgba::rgb(132, 224, 246),
        faceplate_bg: Rgba::rgb(56, 18, 28),
        wood_cheeks: false,
        knob_style: KnobStyle::SilverDaviesPointer,
        hero_display: DisplayWidget::PhosphorOscilloscope,
        liquid_glass: GLASS_CRIMSON_CONSOLE,
        width_px: 880,
        height_px: 420,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fx.swarm",
        display_title: "SYMP Swarm",
        subtitle: "Multi-Tap Spatial Pitch & Cloud Shifter",
        material: ChassisMaterial::MidnightSapphire,
        primary_accent: Rgba::rgb(88, 228, 255),
        secondary_accent: Rgba::rgb(196, 138, 255),
        faceplate_bg: Rgba::rgb(15, 24, 44),
        wood_cheeks: false,
        knob_style: KnobStyle::FrostedLiquidGlass,
        hero_display: DisplayWidget::SpatialRadarXY,
        liquid_glass: GLASS_SAPPHIRE_CYAN,
        width_px: 920,
        height_px: 460,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fx.dynamics",
        display_title: "SYMP Dynamics",
        subtitle: "Dual-Stage VCA & Optical Bus Compressor",
        material: ChassisMaterial::StudioRackSteel,
        primary_accent: Rgba::rgb(246, 198, 92),
        secondary_accent: Rgba::rgb(232, 88, 72),
        faceplate_bg: Rgba::rgb(28, 31, 36),
        wood_cheeks: false,
        knob_style: KnobStyle::VuMeterNeedle,
        hero_display: DisplayWidget::GainReductionVu,
        liquid_glass: GLASS_RACK_STEEL,
        width_px: 920,
        height_px: 400,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fx.filterlab",
        display_title: "SYMP FilterLab",
        subtitle: "Multi-Topology Morphing Analog Filter",
        material: ChassisMaterial::WalnutAndObsidian,
        primary_accent: Rgba::rgb(244, 168, 68),
        secondary_accent: Rgba::rgb(96, 214, 232),
        faceplate_bg: Rgba::rgb(20, 21, 24),
        wood_cheeks: true,
        knob_style: KnobStyle::FlutedVintageBakelite,
        hero_display: DisplayWidget::FilterResponseCurve,
        liquid_glass: GLASS_OBSIDIAN_AMBER,
        width_px: 920,
        height_px: 460,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fx.bubblegum",
        display_title: "SYMP Bubblegum",
        subtitle: "Lo-Fi Cassette Wow, Flutter & Crush",
        material: ChassisMaterial::CreamJapaneseAbs,
        primary_accent: Rgba::rgb(228, 88, 138),
        secondary_accent: Rgba::rgb(82, 188, 198),
        faceplate_bg: Rgba::rgb(238, 230, 218),
        wood_cheeks: false,
        knob_style: KnobStyle::MiniToggleSwitch,
        hero_display: DisplayWidget::TapeHeadReel,
        liquid_glass: GLASS_CREAM_RETRO,
        width_px: 880,
        height_px: 440,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fx.tapecat",
        display_title: "SYMP Reel3",
        subtitle: "Multi-Head Magnetic Tape Echo Machine",
        material: ChassisMaterial::TolexAndChrome,
        primary_accent: Rgba::rgb(242, 178, 84),
        secondary_accent: Rgba::rgb(104, 206, 152),
        faceplate_bg: Rgba::rgb(24, 26, 28),
        wood_cheeks: true,
        knob_style: KnobStyle::FlutedVintageBakelite,
        hero_display: DisplayWidget::TapeHeadReel,
        liquid_glass: GLASS_TOLEX_CHROME,
        width_px: 940,
        height_px: 460,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fx.pump",
        display_title: "SYMP SidePulse",
        subtitle: "Tempo-Synced Ducking & Transient Shaper",
        material: ChassisMaterial::AnodizedCrimson,
        primary_accent: Rgba::rgb(255, 112, 96),
        secondary_accent: Rgba::rgb(108, 236, 212),
        faceplate_bg: Rgba::rgb(48, 16, 24),
        wood_cheeks: false,
        knob_style: KnobStyle::IlluminatedCyanRing,
        hero_display: DisplayWidget::DualEnvelopeCurve,
        liquid_glass: GLASS_CRIMSON_CONSOLE,
        width_px: 880,
        height_px: 420,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fx.timezone",
        display_title: "SYMP ChronoVerb",
        subtitle: "Dual-Line Diffusion & Modulation Delay",
        material: ChassisMaterial::MidnightSapphire,
        primary_accent: Rgba::rgb(82, 216, 255),
        secondary_accent: Rgba::rgb(246, 186, 98),
        faceplate_bg: Rgba::rgb(16, 24, 42),
        wood_cheeks: false,
        knob_style: KnobStyle::IlluminatedCyanRing,
        hero_display: DisplayWidget::PhosphorOscilloscope,
        liquid_glass: GLASS_SAPPHIRE_CYAN,
        width_px: 920,
        height_px: 440,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fx.hall",
        display_title: "SYMP Hall",
        subtitle: "Algorithmic Concert Hall Reverb",
        material: ChassisMaterial::BrushedTitaniumGlass,
        primary_accent: Rgba::rgb(142, 222, 248),
        secondary_accent: Rgba::rgb(234, 202, 138),
        faceplate_bg: Rgba::rgb(32, 38, 46),
        wood_cheeks: false,
        knob_style: KnobStyle::FrostedLiquidGlass,
        hero_display: DisplayWidget::SpectrumAnalyzer32,
        liquid_glass: GLASS_TITANIUM_FROST,
        width_px: 940,
        height_px: 460,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fx.space16",
        display_title: "SYMP Space16",
        subtitle: "16-Channel 3D Ambisonic Spatializer",
        material: ChassisMaterial::BrushedTitaniumGlass,
        primary_accent: Rgba::rgb(112, 238, 224),
        secondary_accent: Rgba::rgb(166, 182, 255),
        faceplate_bg: Rgba::rgb(28, 36, 48),
        wood_cheeks: false,
        knob_style: KnobStyle::FrostedLiquidGlass,
        hero_display: DisplayWidget::SpatialRadarXY,
        liquid_glass: GLASS_TITANIUM_FROST,
        width_px: 960,
        height_px: 480,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fx.graindelay",
        display_title: "SYMP GrainDelay",
        subtitle: "Pitch-Shifted Granular Feedback Delay",
        material: ChassisMaterial::MidnightSapphire,
        primary_accent: Rgba::rgb(122, 212, 255),
        secondary_accent: Rgba::rgb(218, 146, 255),
        faceplate_bg: Rgba::rgb(16, 22, 40),
        wood_cheeks: false,
        knob_style: KnobStyle::FrostedLiquidGlass,
        hero_display: DisplayWidget::GrainCloudWaveform,
        liquid_glass: GLASS_SAPPHIRE_CYAN,
        width_px: 920,
        height_px: 460,
    },
    FaceplateTheme {
        instrument_or_fx_id: "org.symp.fx.console",
        display_title: "SYMP Console",
        subtitle: "Discrete Class-A Analog Channel Strip",
        material: ChassisMaterial::StudioRackSteel,
        primary_accent: Rgba::rgb(242, 186, 86),
        secondary_accent: Rgba::rgb(98, 212, 168),
        faceplate_bg: Rgba::rgb(30, 32, 38),
        wood_cheeks: false,
        knob_style: KnobStyle::VuMeterNeedle,
        hero_display: DisplayWidget::GainReductionVu,
        liquid_glass: GLASS_RACK_STEEL,
        width_px: 960,
        height_px: 440,
    },
];

/// Look up a hardware faceplate & Liquid Glass skin by reverse-DNS instrument or FX ID.
#[inline]
pub fn lookup_faceplate(id: &str) -> Option<&'static FaceplateTheme> {
    let mut i = 0;
    while i < SYMP_FACEPLATE_CATALOG.len() {
        let theme = &SYMP_FACEPLATE_CATALOG[i];
        if str_eq(theme.instrument_or_fx_id, id) {
            return Some(theme);
        }
        i += 1;
    }
    None
}

#[inline]
const fn str_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut i = 0;
    while i < ab.len() {
        if ab[i] != bb[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_has_expected_count_and_unique_ids() {
        assert_eq!(SYMP_FACEPLATE_CATALOG.len(), 52);

        let mut instrument_count = 0usize;
        let mut fx_count = 0usize;

        for (i, theme) in SYMP_FACEPLATE_CATALOG.iter().enumerate() {
            assert!(!theme.instrument_or_fx_id.is_empty());
            assert!(theme.instrument_or_fx_id.starts_with("org.symp."));
            assert!(!theme.display_title.is_empty());
            assert!(!theme.subtitle.is_empty());
            assert!(theme.width_px >= 640 && theme.width_px <= 1920);
            assert!(theme.height_px >= 320 && theme.height_px <= 1200);
            assert!(theme.liquid_glass.blur_radius_px > 0.0);
            assert!(
                theme.liquid_glass.specular_alpha > 0.0 && theme.liquid_glass.specular_alpha <= 1.0
            );
            assert!(theme.liquid_glass.elevation_shadow >= 0.0);

            if theme.is_fx() {
                fx_count += 1;
            } else {
                instrument_count += 1;
            }

            for other in &SYMP_FACEPLATE_CATALOG[i + 1..] {
                assert_ne!(
                    theme.instrument_or_fx_id, other.instrument_or_fx_id,
                    "duplicate faceplate id: {}",
                    theme.instrument_or_fx_id
                );
            }
        }

        assert_eq!(instrument_count, 39);
        assert_eq!(fx_count, 13);
    }

    #[test]
    fn lookup_resolves_every_entry_and_rejects_unknown() {
        for theme in SYMP_FACEPLATE_CATALOG {
            let found = lookup_faceplate(theme.instrument_or_fx_id)
                .expect("every catalog entry must resolve via lookup_faceplate");
            assert_eq!(found, theme);
        }
        assert!(lookup_faceplate("org.symp.nonexistent").is_none());
        assert!(lookup_faceplate("").is_none());
    }

    #[test]
    fn rgba_f32_conversion_is_normalized() {
        let c = Rgba::new(255, 0, 128, 255).to_f32_array();
        assert!((c[0] - 1.0).abs() < 1e-6);
        assert!((c[1] - 0.0).abs() < 1e-6);
        assert!((c[2] - (128.0 / 255.0)).abs() < 1e-6);
        assert!((c[3] - 1.0).abs() < 1e-6);
    }
}
