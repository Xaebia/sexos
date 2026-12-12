//! Clean-room physical modeling Single-Reed & Double-Reed Woodwinds in Rust
//! (Clarinets: Bb, Eb, Bass; Saxophones: Soprano, Alto, Tenor, Baritone;
//!  Double Reeds: Oboe, English Horn, Bassoon, Contrabassoon)
//! running at 2x oversampling (96 kHz internal -> 48 kHz stereo output).
//!
//! Architecture (from Woodwind Aeroacoustics Specification):
//!   - 2-pass Tustin dynamic inward-striking cane reed oscillator + Kelvin-Voigt lay contact
//!   - Cancellation-free Citardauq ZDF Bernoulli volume flow + double-reed staple vortex loss R_v
//!   - Cylindrical half-period inverting waveguide (Clarinets: odd chalumeau + clarion break + 12th)
//!   - Conical full-period waveguide + spherical-wave Allpass1 apex dispersion (Sax & Double Reeds)
//!   - Iconic 3-biquad radiation/formant bank, key-click noise, sub-tone breathiness,
//!     stochastic Flutter Tongue, stochastic Growl, and SYMP-ready `ReedSynth` MIDI router.

use crate::instrument::{ControlGroup, ControlSpec, PmsInstrument};
use crate::bowed_string::MicroTuningPreset;
use crate::dsp::{
    midi_to_hz, Allpass1, Biquad, DcBlocker, Decimator2x, DelayLine, OnePole, PinkNoise, TWO_PI,
};
use crate::reverb::StageAmbience;
use crate::wear::{Wear, WearDomain};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoreType {
    Cylindrical,
    Conical,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReedType {
    SingleReed,
    DoubleReed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReedKind {
    // Clarinets (3)
    BbClarinet,
    EbClarinet,
    BassClarinet,
    // Saxophones (4)
    SopranoSax,
    AltoSax,
    TenorSax,
    BaritoneSax,
    // Double Reeds (4)
    Oboe,
    EnglishHorn,
    Bassoon,
    Contrabassoon,
}

#[derive(Clone, Copy, Debug)]
pub struct ReedAcoustics {
    pub bore: BoreType,
    pub reed: ReedType,
    pub reed_f_hz: f64,
    pub reed_q: f64,
    pub p_close: f64,
    pub zeta: f64,
    pub lay_eps: f64,
    pub slit_gamma: f64,
    pub r_vortex: f64,
    pub g_ref: f64,
    pub visco_fc: f64,
    pub bell_fc: f64,
    pub cone_ap_a: f64,
    pub dc_loop_hz: f64,
    pub rad_hp_hz: f64,
    pub pad_click_hz: f64,
    pub f1: (f64, f64, f64),
    pub f2: (f64, f64, f64),
    pub f3_shelf: (f64, f64, f64),
    pub note_min: f64,
    pub note_max: f64,
    pub break_note: f64,
}

impl ReedKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::BbClarinet => "bb_clarinet",
            Self::EbClarinet => "eb_clarinet",
            Self::BassClarinet => "bass_clarinet",
            Self::SopranoSax => "soprano_sax",
            Self::AltoSax => "alto_sax",
            Self::TenorSax => "tenor_sax",
            Self::BaritoneSax => "baritone_sax",
            Self::Oboe => "oboe",
            Self::EnglishHorn => "english_horn",
            Self::Bassoon => "bassoon",
            Self::Contrabassoon => "contrabassoon",
        }
    }

    pub fn spec(self) -> ReedAcoustics {
        match self {
            Self::BbClarinet => ReedAcoustics {
                bore: BoreType::Cylindrical, reed: ReedType::SingleReed,
                reed_f_hz: 2800.0, reed_q: 1.18, p_close: 1.00, zeta: 0.56, lay_eps: 0.10,
                slit_gamma: 1.00, r_vortex: 0.00, g_ref: 0.962, visco_fc: 7800.0, bell_fc: 1750.0,
                cone_ap_a: 0.0, dc_loop_hz: 10.0, rad_hp_hz: 350.0, pad_click_hz: 520.0,
                f1: (820.0, 1.50, -10.5), f2: (1730.0, 2.95, 5.8), f3_shelf: (2400.0, 0.70, -4.3),
                note_min: 50.0, note_max: 92.0, break_note: 69.0,
            },
            Self::EbClarinet => ReedAcoustics {
                bore: BoreType::Cylindrical, reed: ReedType::SingleReed,
                reed_f_hz: 3400.0, reed_q: 1.25, p_close: 1.00, zeta: 0.58, lay_eps: 0.09,
                slit_gamma: 1.00, r_vortex: 0.00, g_ref: 0.962, visco_fc: 9400.0, bell_fc: 2100.0,
                cone_ap_a: 0.0, dc_loop_hz: 24.0, rad_hp_hz: 450.0, pad_click_hz: 640.0,
                f1: (1080.0, 1.50, -9.5), f2: (2280.0, 2.85, 6.2), f3_shelf: (3200.0, 0.70, -3.5),
                note_min: 55.0, note_max: 96.0, break_note: 74.0,
            },
            Self::BassClarinet => ReedAcoustics {
                bore: BoreType::Cylindrical, reed: ReedType::SingleReed,
                reed_f_hz: 1520.0, reed_q: 1.22, p_close: 0.98, zeta: 0.58, lay_eps: 0.11,
                slit_gamma: 1.00, r_vortex: 0.00, g_ref: 0.966, visco_fc: 7200.0, bell_fc: 1500.0,
                cone_ap_a: 0.0, dc_loop_hz: 12.0, rad_hp_hz: 270.0, pad_click_hz: 340.0,
                f1: (360.0, 0.70, -13.0), f2: (760.0, 1.75, 5.5), f3_shelf: (1800.0, 0.70, 5.0),
                note_min: 34.0, note_max: 77.0, break_note: 76.0,
            },
            Self::SopranoSax => ReedAcoustics {
                bore: BoreType::Conical, reed: ReedType::SingleReed,
                reed_f_hz: 3100.0, reed_q: 2.1, p_close: 1.05, zeta: 0.70, lay_eps: 0.10,
                slit_gamma: 1.00, r_vortex: 0.04, g_ref: 0.965, visco_fc: 8400.0, bell_fc: 2400.0,
                cone_ap_a: -0.36, dc_loop_hz: 22.0, rad_hp_hz: 200.0, pad_click_hz: 560.0,
                f1: (980.0, 1.73, -8.0), f2: (1890.0, 1.25, 7.0), f3_shelf: (3250.0, 0.70, -5.5),
                note_min: 56.0, note_max: 88.0, break_note: 0.0,
            },
            Self::AltoSax => ReedAcoustics {
                bore: BoreType::Conical, reed: ReedType::SingleReed,
                reed_f_hz: 2450.0, reed_q: 2.0, p_close: 1.00, zeta: 0.76, lay_eps: 0.11,
                slit_gamma: 1.00, r_vortex: 0.04, g_ref: 0.968, visco_fc: 7000.0, bell_fc: 1800.0,
                cone_ap_a: -0.46, dc_loop_hz: 18.0, rad_hp_hz: 165.0, pad_click_hz: 460.0,
                f1: (920.0, 3.80, -10.8), f2: (1510.0, 0.80, 2.1), f3_shelf: (2962.0, 0.70, -4.5),
                note_min: 49.0, note_max: 81.0, break_note: 0.0,
            },
            Self::TenorSax => ReedAcoustics {
                bore: BoreType::Conical, reed: ReedType::SingleReed,
                reed_f_hz: 1950.0, reed_q: 1.9, p_close: 0.98, zeta: 0.76, lay_eps: 0.12,
                slit_gamma: 1.00, r_vortex: 0.04, g_ref: 0.970, visco_fc: 7200.0, bell_fc: 1950.0,
                cone_ap_a: -0.52, dc_loop_hz: 15.0, rad_hp_hz: 155.0, pad_click_hz: 380.0,
                f1: (770.0, 3.20, -3.5), f2: (1290.0, 1.57, 4.0), f3_shelf: (3600.0, 0.70, -2.5),
                note_min: 44.0, note_max: 76.0, break_note: 0.0,
            },
            Self::BaritoneSax => ReedAcoustics {
                bore: BoreType::Conical, reed: ReedType::SingleReed,
                reed_f_hz: 1450.0, reed_q: 1.8, p_close: 0.95, zeta: 0.78, lay_eps: 0.13,
                slit_gamma: 1.00, r_vortex: 0.05, g_ref: 0.972, visco_fc: 5400.0, bell_fc: 1200.0,
                cone_ap_a: -0.62, dc_loop_hz: 12.0, rad_hp_hz: 120.0, pad_click_hz: 290.0,
                f1: (660.0, 1.35, -8.5), f2: (1540.0, 3.00, 10.2), f3_shelf: (2600.0, 0.70, 0.5),
                note_min: 36.0, note_max: 69.0, break_note: 0.0,
            },
            Self::Oboe => ReedAcoustics {
                bore: BoreType::Conical, reed: ReedType::DoubleReed,
                reed_f_hz: 2722.6, reed_q: 2.53, p_close: 1.012, zeta: 1.145, lay_eps: 0.015,
                slit_gamma: 1.107, r_vortex: 0.010, g_ref: 0.9702, visco_fc: 12776.0, bell_fc: 1952.0,
                cone_ap_a: -0.181, dc_loop_hz: 24.0, rad_hp_hz: 467.1, pad_click_hz: 620.0,
                f1: (764.7, 3.00, -16.0), f2: (592.0, 2.88, 16.0), f3_shelf: (4246.2, 0.655, 8.73),
                note_min: 58.0, note_max: 91.0, break_note: 0.0,
            },
            Self::EnglishHorn => ReedAcoustics {
                bore: BoreType::Conical, reed: ReedType::DoubleReed,
                reed_f_hz: 2727.5, reed_q: 1.52, p_close: 1.043, zeta: 1.180, lay_eps: 0.026,
                slit_gamma: 1.160, r_vortex: 0.020, g_ref: 0.9754, visco_fc: 9856.0, bell_fc: 2534.8,
                cone_ap_a: -0.700, dc_loop_hz: 20.0, rad_hp_hz: 301.2, pad_click_hz: 500.0,
                f1: (1386.2, 2.49, -12.17), f2: (1691.2, 3.00, 8.32), f3_shelf: (2460.9, 0.950, -15.55),
                note_min: 52.0, note_max: 84.0, break_note: 0.0,
            },
            Self::Bassoon => ReedAcoustics {
                bore: BoreType::Conical, reed: ReedType::DoubleReed,
                reed_f_hz: 800.0, reed_q: 1.99, p_close: 1.020, zeta: 1.191, lay_eps: 0.038,
                slit_gamma: 1.181, r_vortex: 0.051, g_ref: 0.9732, visco_fc: 2200.0, bell_fc: 1485.6,
                cone_ap_a: -0.758, dc_loop_hz: 12.0, rad_hp_hz: 194.6, pad_click_hz: 320.0,
                f1: (767.4, 2.88, -7.28), f2: (566.4, 3.00, 16.0), f3_shelf: (2364.4, 0.866, 8.30),
                note_min: 34.0, note_max: 75.0, break_note: 0.0,
            },
            Self::Contrabassoon => ReedAcoustics {
                bore: BoreType::Conical, reed: ReedType::DoubleReed,
                reed_f_hz: 658.0, reed_q: 2.00, p_close: 1.020, zeta: 1.200, lay_eps: 0.015,
                slit_gamma: 1.094, r_vortex: 0.020, g_ref: 0.9688, visco_fc: 4029.0, bell_fc: 2391.0,
                cone_ap_a: -0.352, dc_loop_hz: 8.0, rad_hp_hz: 96.1, pad_click_hz: 220.0,
                f1: (302.1, 0.60, 13.08), f2: (862.7, 2.80, -12.57), f3_shelf: (1392.0, 0.850, 13.20),
                note_min: 22.0, note_max: 58.0, break_note: 0.0,
            },
        }
    }
}

// FIT-BEGIN (generated by the fitting scripts; indices as in `tune_x`)
fn fitted(kind: ReedKind) -> &'static [(usize, f64)] {
    match kind {
        ReedKind::BbClarinet => &[(0, 282.3), (1, 3.5), (2, 5.64), (3, 578.4), (4, 0.87), (5, 5.05), (6, 481.8), (7, 0.5), (8, -1.71), (9, 2428.2), (10, 2.66), (11, 2.21), (12, 4753.9), (13, 1.42), (14, 15.78), (15, 10194.0), (16, 0.5), (17, -11.51), (18, 1500.0), (19, 18.38), (20, -2.28), (21, 0.006325543355272477), (22, -1.2402369475802593), (26, 0.3587747621839646), (28, -6.106694649446677), (29, 0.03), (45, 0.4209106116057294)],
        ReedKind::EbClarinet => &[(0, 376.81404000000003), (1, 3.5), (2, 5.64), (3, 772.04832), (4, 0.87), (5, 5.05), (6, 643.10664), (7, 0.5), (8, -1.71), (9, 3241.1613599999996), (10, 2.66), (11, 2.21), (12, 6345.505719999999), (13, 1.42), (14, 15.78), (15, 13606.9512), (16, 0.5), (17, -11.51), (18, 1500.0), (19, 18.38), (20, -2.28), (21, 0.006325543355272477), (22, -1.2402369475802593), (26, 0.3587747621839646), (28, -6.106694649446677), (29, 0.03), (45, 0.4209106116057294)],
        ReedKind::BassClarinet => &[(0, 114.8), (1, 1.48), (2, -3.18), (3, 578.4), (4, 2.2), (5, 2.6), (6, 832.8), (7, 2.2), (8, -2.07), (9, 1514.3), (10, 1.43), (11, -3.4), (12, 2226.6), (13, 2.2), (14, 0.64), (15, 10194.0), (16, 2.2), (17, -0.12), (18, 1500.0), (19, 13.25), (20, 3.48), (21, 0.002275), (22, -18.405362333526895), (25, 0.75), (26, 0.10234025684087095), (28, -2.9618299199160165), (30, 0.7), (45, -3.20711040535002), (54, -23.326343614110503), (55, 0.0)],
        ReedKind::SopranoSax => &[(0, 294.6), (1, 1.18), (2, 16.0), (3, 384.7), (4, 0.82), (5, 3.59), (6, 1550.2), (7, 2.2), (8, 8.43), (9, 3105.6), (10, 2.2), (11, 0.44), (12, 4884.0), (13, 2.2), (14, 9.79), (15, 8366.9), (16, 1.36), (17, -10.31), (18, 1500.0), (19, -1.05), (20, 8.96), (21, 0.009075), (22, 16.20550773946518), (23, 6.0), (24, 180.0), (25, 0.75), (26, 0.19742728156123276), (27, 0.47), (28, 2.6505608009630635), (29, 0.03), (34, -3.0), (35, 1.0), (36, 1.5764), (37, 1578.565), (38, 0.8172), (39, 0.4306), (42, 2588.4012), (43, 2.5496), (45, -1.7271329814769012)],
        ReedKind::AltoSax => &[(0, 221.7), (1, 0.904), (2, 6.89), (3, 448.4), (4, 0.904), (5, 7.29), (6, 906.9), (7, 0.904), (8, -1.2), (9, 1833.9), (10, 0.904), (11, -4.11), (12, 3708.7), (13, 0.904), (14, 15.0), (15, 7500.0), (16, 0.904), (17, -9.6), (18, 1500.0), (19, 30.0), (20, -5.22), (21, 0.023394), (22, -17.64763945499221), (25, 0.95), (26, 0.18901398153121068), (27, 0.5301), (28, 8.49928493082792), (32, 1.0), (33, 0.6211), (34, -6.0), (35, 1.115), (36, 2.0005), (37, 868.8056), (38, 0.9174), (39, 0.4112), (42, 1975.8594), (43, 2.5183), (45, 5.76276739026092), (46, 0.0), (48, 0.7311), (49, 1.0), (50, 0.0), (51, 0.393), (53, 1.0), (54, 0.0), (55, 0.0), (56, 1.5)],
        ReedKind::TenorSax => &[(0, 166.1), (1, 0.829), (2, -5.69), (3, 355.9), (4, 0.829), (5, 9.08), (6, 762.6), (7, 0.829), (8, -0.77), (9, 1633.8), (10, 0.829), (11, 0.78), (12, 3500.5), (13, 0.829), (14, 10.05), (15, 7500.0), (16, 0.829), (17, -8.31), (18, 1500.0), (19, 30.0), (20, 1.32), (21, 0.012604), (22, 0.0), (23, 6.0), (25, 0.95), (26, 0.2132593340905176), (27, 0.47), (28, -8.7), (32, 1.0), (33, 0.6138), (34, -6.0), (36, 1.2271), (37, 640.0), (38, 0.9916), (39, 0.36), (42, 7332.934), (43, 0.8203), (44, 0.0), (45, -2.7886780424804978), (46, 0.0), (48, 0.863), (49, 1.2931), (50, 0.0331), (51, 1.5084), (53, 2.2106), (54, -18.0), (55, 0.0), (56, 1.5)],
        ReedKind::BaritoneSax => &[(0, 114.8), (1, 0.5), (2, -8.29), (3, 458.7), (4, 2.2), (5, 8.43), (6, 749.6), (7, 2.2), (8, -8.84), (9, 1864.5), (10, 0.81), (11, 16.0), (12, 4675.5), (13, 0.5), (14, -4.05), (15, 4144.6), (16, 2.2), (17, -5.65), (18, 1500.0), (19, -9.88), (20, -5.73), (21, 0.000339), (22, 40.0), (23, 6.0), (25, 0.95), (26, 0.21104821524395817), (27, 0.6296), (28, 0.6301802772901308), (29, 0.004), (30, 0.3), (34, -6.0), (35, 0.8848), (38, 0.7), (39, 0.4257), (42, 1699.6285), (43, 2.0401), (44, 1.5), (45, -5.123739149627588)],
        ReedKind::Oboe => &[(0, 372.9), (1, 1.074), (2, 8.27), (3, 679.7), (4, 1.074), (5, 1.12), (6, 1238.8), (7, 1.074), (8, 12.28), (9, 2257.8), (10, 1.074), (11, 15.0), (12, 4115.0), (13, 1.074), (14, -2.35), (15, 7500.0), (16, 1.074), (17, -3.29), (18, 1500.0), (19, 5.44), (20, 9.0), (21, 0.030153), (22, 13.16457011955142), (23, 35.0), (26, 0.21736833863517166), (27, 0.6667), (28, -2.3019967587744428), (32, 1.0), (33, 1.0), (34, -21.0), (35, 1.1251), (36, 1.0), (37, 965.3407), (38, 0.9391), (39, 0.395), (42, 6015.1043), (43, 2.5027), (45, -4.853005978618617), (46, 0.0), (48, 0.4939), (49, 1.0), (50, 0.0293), (51, 1.0), (53, 1.0), (54, 0.0), (55, 0.0), (56, 1.0)],
        ReedKind::EnglishHorn => &[(0, 263.7), (1, 0.955), (2, 2.13), (3, 515.1), (4, 0.955), (5, 2.87), (6, 1006.2), (7, 0.955), (8, 11.98), (9, 1965.5), (10, 0.955), (11, 3.83), (12, 3839.5), (13, 0.955), (14, -10.8), (15, 7500.0), (16, 0.955), (17, -7.6), (18, 1500.0), (19, 5.58), (20, 9.0), (21, 0.033912), (22, 8.915958005791394), (23, 6.0), (26, 0.09650466386952664), (27, 0.47), (28, -0.9254057849098245), (32, 0.8608), (33, 1.0), (34, -21.0), (35, 0.9617), (36, 1.2586), (37, 908.1818), (38, 0.868), (39, 0.36), (42, 6015.1043), (43, 2.076), (45, -3.969968701967029), (46, 0.0), (48, 0.7856), (49, 1.0), (50, 0.0), (51, 1.0), (53, 1.0), (54, 0.0), (55, 0.0), (56, 1.5)],
        ReedKind::Bassoon => &[(0, 93.2), (1, 0.708), (2, -2.04), (3, 224.2), (4, 0.708), (5, 1.41), (6, 539.2), (7, 0.708), (8, 7.05), (9, 1296.8), (10, 0.708), (11, 0.25), (12, 3118.6), (13, 0.708), (14, -3.43), (15, 7500.0), (16, 0.708), (17, -0.9), (18, 1500.0), (19, -2.99), (20, 7.15), (21, 0.002803), (22, 7.470372534879691), (23, 60.0), (25, 0.95), (26, 0.07498307771084964), (27, 0.509), (28, -1.6185136277099703), (32, 1.7451), (33, 0.7676), (36, 0.9889), (37, 562.4953), (38, 0.94), (39, 0.4485), (42, 1280.7568), (44, 0.0), (45, -4.1878178556888574), (46, 0.0), (48, 0.7311), (49, 1.0), (50, 0.0), (51, 1.0), (53, 1.0), (54, -19.6), (55, -2.7828956893068195), (56, 1.5)],
        ReedKind::Contrabassoon => &[(0, 46.6), (1, 0.597), (2, -4.13), (3, 128.8), (4, 0.597), (5, -4.59), (6, 355.8), (7, 0.597), (8, 10.61), (9, 982.8), (10, 0.597), (11, -0.98), (12, 2714.9), (13, 0.597), (14, -5.87), (15, 7500.0), (16, 0.597), (17, 2.08), (18, 1500.0), (19, 12.71), (20, 5.64), (21, 0.007353), (22, 6.7407856235666435), (23, 12.0), (25, 0.95), (26, 0.1754801222548353), (27, 0.5423), (28, -5.5499811652268445), (32, 1.0), (33, 1.0), (34, -17.0), (35, 1.081), (36, 1.0034), (37, 373.0617), (38, 0.9), (39, 0.4264), (42, 1277.7615), (43, 2.8793), (44, 1.5), (45, -4.487604179823372), (46, 0.0), (48, 0.0), (49, 1.0), (50, 0.0), (51, 1.0), (53, 1.0), (54, -19.0), (55, 0.0), (56, 1.8)],
        #[allow(unreachable_patterns)]
        _ => &[],
    }
}
// FIT-END

const NX: usize = 60;

/// Per-instrument fitted voicing (v2). Layout:
///  0..18  six radiation sections (Hz, Q, dB): open-hole lattice, bell and body colouring
///  18..21 dynamic shelf: corner Hz, dB per unit expression, dB per octave of register
///  21,22  turbulence noise amplitude, its dB per unit expression
///  23..26 attack ms (hard tongue, breath), starting mouth pressure
///  26     lateral stereo field level   27 spare
///  28     level dB per unit expression 29 tongue burst   30,31 spare
fn tune_x(kind: ReedKind) -> [f64; NX] {
    let mut x = [0.0; NX];
    for i in 0..6 {
        x[3 * i] = 300.0 * 2f64.powi(i as i32);
        x[3 * i + 1] = 1.4;
    }
    x[18] = 2000.0;
    let s = kind.spec();
    let (ah, as_, e0) = if s.bore == BoreType::Cylindrical { (95.0, 380.0, 0.02) } else { (18.0, 98.0, 0.05) };
    x[23] = ah;
    x[24] = as_;
    x[25] = e0 * 0.0 + 0.6;
    x[31] = 0.12;
    x[32] = if kind == ReedKind::Bassoon { 2.0 } else { 1.0 };
    x[33] = 1.0;
    x[35] = if s.bore == BoreType::Cylindrical { 1.0 } else { 0.97 };
    x[43] = 1.0;
    x[49] = 1.0;
    x[56] = 1.0;
    x[51] = 1.0;
    x[53] = 1.0;
    x[36] = 1.0;
    // cone truncation: stub frequency c / 2 x1 (Hz), stub reflection, largest share of the period
    x[37] = match kind {
        ReedKind::SopranoSax => 1250.0,
        ReedKind::AltoSax => 880.0,
        ReedKind::TenorSax => 640.0,
        ReedKind::BaritoneSax => 440.0,
        ReedKind::Oboe => 1500.0,
        ReedKind::EnglishHorn => 1000.0,
        ReedKind::Bassoon => 520.0,
        ReedKind::Contrabassoon => 260.0,
        _ => 1000.0,
    };
    x[38] = 0.97;
    x[42] = 3.0 * x[37];
    x[39] = 0.36;
    x[34] = match kind {
        ReedKind::Contrabassoon | ReedKind::Bassoon => -10.0,
        _ => 0.0,
    };
    x[40] = if s.bore == BoreType::Cylindrical { 0.0 } else { 5.0 };
    x[41] = 3.0;
    x[27] = if s.bore == BoreType::Cylindrical { 0.86 } else { 0.70 };
    x[30] = if s.bore == BoreType::Cylindrical { 0.5 } else { 0.0 };
    for &(i, v) in fitted(kind) {
        x[i] = v;
    }
    x
}

#[derive(Clone, Copy, Debug)]
pub struct ReedParams {
    /// Blowing pressure / expression [0.0..1.0]
    pub expression: f64,
    /// Embouchure reed stiffness / brightness [0.0..1.0]
    pub embouchure: f64,
    /// Sub-tone smoky air leak [0.0..1.0] (single-reed Jazz/Clarinet breathiness)
    pub sub_tone: f64,
    /// Key-click mechanical noise [0.0..1.0]
    pub key_click: f64,
    /// Register vent / overblow [0.0..1.0] (12th on Clarinet, octave on Sax/Double Reed)
    pub overblow: f64,
    /// Vibrato rate in Hz
    pub vibrato_rate: f64,
    /// Vibrato depth in cents
    pub vibrato_depth: f64,
    /// Stochastic Flutter Tongue [0.0..1.0]
    pub flutter_tongue: f64,
    /// Stochastic Vocal Growl [0.0..1.0]
    pub growl: f64,
    /// Growl vocal pitch in Hz
    pub growl_freq: f64,
    /// Portamento / legato time in ms
    pub portamento_ms: f64,
    /// Staccato damping [0.0..1.0]
    pub staccato: f64,
    /// Smooth RMS compression [0.0..1.0]
    pub compression: f64,
    /// Concert A tuning in Hz (440.0 or 432.0)
    pub tuning_hz: f64,
    /// Live pitch bend in semitones
    pub pitch_bend: f64,
    /// 12-note microtuning cent offsets
    pub micro_tuning_cents: [f64; 12],
    /// Room ambience [0.0..1.0]
    pub ambience: f64,
    /// Room size [0.35..1.5]
    pub room_size: f64,
    /// Master volume
    pub volume: f64,
    /// Cane stiffness, 0.5 = the calibrated reed (soft .. hard)
    pub reed_strength: f64,
    /// How much reed is taken into the mouth, 0.5 = calibrated
    pub reed_position: f64,
    /// Vocal-tract resonance coupled to the reed, 0.5 = neutral
    pub throat: f64,
    /// Tongue hardness of the attack, 0.5 = calibrated
    pub tongue: f64,
    /// Turbulence (breath) noise scale, 1.0 = calibrated
    pub breath_noise: f64,
    /// Flutter rate scale, 1.0 = calibrated
    pub flutter_rate: f64,
    /// 0 = diaphragm (pressure) vibrato, 1 = jaw (pitch) vibrato
    pub vibrato_type: f64,
    pub multiphonic: f64,
    pub alt_fingering: f64,
    pub half_hole: f64,
    pub slap: f64,
    pub pad_noise: f64,
    pub bell_mute: f64,
    /// Bore / mouthpiece scale, 0.5 = calibrated
    pub bore_scale: f64,
    /// Radiation formant shift, 0.5 = calibrated
    pub formant_shift: f64,
    pub distance: f64,
    /// -1 left .. +1 right
    pub angle: f64,
    /// Stereo width scale, 1.0 = calibrated
    pub mic_spread: f64,
    /// Aftertouch: extra breath pressure
    pub pressure: f64,
    /// Per-note bend (MPE), semitones
    pub note_bend: f64,
    /// Per-note timbre (MPE), offsets the embouchure; 0.5 = neutral
    pub timbre: f64,
}

impl Default for ReedParams {
    fn default() -> Self {
        Self {
            expression: 0.72,
            embouchure: 0.50,
            sub_tone: 0.30,
            key_click: 0.35,
            overblow: 0.0,
            vibrato_rate: 5.2,
            vibrato_depth: 0.0,
            flutter_tongue: 0.0,
            growl: 0.0,
            growl_freq: 84.0,
            portamento_ms: 10.0,
            staccato: 0.0,
            compression: 0.35,
            tuning_hz: 440.0,
            pitch_bend: 0.0,
            micro_tuning_cents: [0.0; 12],
            ambience: 0.55,
            room_size: 1.20,
            volume: 1.0,
            reed_strength: 0.5,
            reed_position: 0.5,
            throat: 0.5,
            tongue: 0.5,
            breath_noise: 1.0,
            flutter_rate: 1.0,
            vibrato_type: 1.0,
            multiphonic: 0.0,
            alt_fingering: 0.0,
            half_hole: 0.0,
            slap: 0.0,
            pad_noise: 0.35,
            bell_mute: 0.0,
            bore_scale: 0.5,
            formant_shift: 0.5,
            distance: 0.35,
            angle: 0.0,
            mic_spread: 1.0,
            pressure: 0.0,
            note_bend: 0.0,
            timbre: 0.5,
        }
    }
}

pub struct ReedVoice {
    kind: ReedKind,
    fs_os: f64,

    // Dynamic inward-striking reed oscillator state (h = 1 rest, h <= 0 beaten shut)
    reed_h: f64,
    reed_v: f64,
    reed_a: f64,
    dp_prev: f64,

    // Bore waveguide & in-loop acoustic filters
    bore_delay: DelayLine,
    visco_lp: OnePole,
    bell_lp: OnePole,
    cone_ap: Allpass1,
    cone_hp: Biquad,
    dc_loop: DcBlocker,
    vent_hp: DcBlocker,
    asym_lp: OnePole,
    asym_dc: DcBlocker,
    asym_hp: Biquad,

    // Radiation & 3-biquad iconic woodwind formant bank
    rad_hp: DcBlocker,
    rad_hp_cl: Biquad,
    expr_lp: OnePole,
    eq_update_ctr: u32,
    f1: Biquad,
    f2: Biquad,
    f3_shelf: Biquad,
    decimator: Decimator2x,

    // Noise, key-click & FX
    noise: PinkNoise,
    breath_bp: Biquad,
    pad_bp: Biquad,
    rod_bp: Biquad,
    fl_jit_lp: OnePole,
    gr_jit_lp: OnePole,
    ambience: StageAmbience,

    // Envelopes & modulation
    active: bool,
    releasing: bool,
    note: f64,
    target_note: f64,
    velocity: f64,
    env: f64,
    attack_rate: f64,
    release_rate: f64,
    click_env: f64,
    portamento_coeff: f64,
    vib_phase: f64,
    vib_wander: f64,
    fl_phase: f64,
    gr_phase: f64,
    expr_smooth: f64,
    comp_env: f64,
    energy: f64,
    wet_tail_env: f64,

    // v2: fitted voicing, pitch servo, transitions, stereo field, wear
    x: [f64; NX],
    rad: [Biquad; 6],
    rad_shelf: Biquad,
    rad_on: bool,
    lvl_gain: f64,
    zc_lp1: Biquad,
    zc_lp2: Biquad,
    zc_prev: f64,
    zc_n: f64,
    zc_pk: f64,
    zc_arm: bool,
    tune_c: f64,
    tune_mem: [f32; 128],
    f0_now: f64,
    trans: f64,
    trans_rate: f64,
    trans_depth: f64,
    burst: f64,
    throat_bp: Biquad,
    mute_lp: OnePole,
    side_dl: DelayLine,
    side_lp: OnePole,
    wear: Wear,
    wl: [f64; 5],
    w_cents: f64,
    w_leak: f64,
    w_leak_s: f64,
    rel_scale: f64,
    rad_scale: f64,
    kick: f64,
    kick_rate: f64,
    on_lp: OnePole,
    hole_lp: Biquad,
    pb_s: f64,
    stub_lp: OnePole,
    vt_w: f64,
    u_prev: f64,
    bore2: DelayLine,
    t1m: f64,
    t2m: f64,
    ov: f64,
    ov_decay: f64,
    q_dl: DelayLine,
    q_lp: OnePole,
    q_hp: OnePole,
    q_fb: f64,
    q_rad: f64,
}

impl ReedVoice {
    pub fn new(kind: ReedKind, fs_out: f64, seed: u64) -> Self {
        let fs_os = fs_out * 2.0;
        let spec = kind.spec();
        let max_bore = 4096usize; // headroom down to Contrabassoon Bb0 (29.14 Hz)

        let mut visco_lp = OnePole::new();
        visco_lp.set_cutoff(fs_os, spec.visco_fc);
        let mut bell_lp = OnePole::new();
        bell_lp.set_cutoff(fs_os, spec.bell_fc);
        let mut asym_lp = OnePole::new();
        asym_lp.set_cutoff(fs_os, 2800.0);
        let mut fl_jit_lp = OnePole::new();
        fl_jit_lp.set_cutoff(fs_os, 4.0);
        let mut gr_jit_lp = OnePole::new();
        gr_jit_lp.set_cutoff(fs_os, 6.0);
        let mut expr_lp = OnePole::new();
        expr_lp.set_cutoff(fs_os, 3800.0);
        let asym_hp_hz = match kind {
            ReedKind::EbClarinet => 1380.0,
            ReedKind::BassClarinet => 1450.0,
            _ => 1050.0,
        };
        let rad_hp_q = match kind {
            ReedKind::Oboe => 0.536,
            ReedKind::EnglishHorn => 0.688,
            ReedKind::Bassoon => 0.502,
            ReedKind::Contrabassoon => 0.675,
            _ => 0.92,
        };
        let asym_hp = match kind {
            ReedKind::Oboe => Biquad::lowpass(fs_os, 1688.8, 1.282),
            ReedKind::EnglishHorn => Biquad::lowpass(fs_os, 1956.3, 0.500),
            ReedKind::Bassoon => Biquad::lowpass(fs_os, 1551.7, 1.053),
            ReedKind::Contrabassoon => Biquad::lowpass(fs_os, 1378.4, 1.277),
            _ => Biquad::highpass(fs_os, asym_hp_hz, 0.707),
        };

        Self {
            kind,
            fs_os,
            reed_h: 1.0,
            reed_v: 0.0,
            reed_a: 0.0,
            dp_prev: 0.0,
            bore_delay: DelayLine::new(max_bore),
            visco_lp,
            bell_lp,
            cone_ap: Allpass1::new(spec.cone_ap_a),
            cone_hp: Biquad::highpass(fs_os, 60.0, 0.7071),
            dc_loop: DcBlocker::new(fs_os, spec.dc_loop_hz),
            vent_hp: DcBlocker::new(fs_os, 380.0),
            asym_lp,
            asym_dc: DcBlocker::new(fs_os, 35.0),
            asym_hp,
            rad_hp: DcBlocker::new(fs_os, spec.rad_hp_hz),
            rad_hp_cl: Biquad::highpass(fs_os, spec.rad_hp_hz, rad_hp_q),
            expr_lp,
            eq_update_ctr: 0,
            f1: Biquad::peaking(fs_os, spec.f1.0, spec.f1.1, spec.f1.2),
            f2: Biquad::peaking(fs_os, spec.f2.0, spec.f2.1, spec.f2.2),
            f3_shelf: Biquad::high_shelf(fs_os, spec.f3_shelf.0, spec.f3_shelf.1, spec.f3_shelf.2),
            decimator: Decimator2x::new(fs_os),
            noise: PinkNoise::new(seed),
            breath_bp: Biquad::bandpass_peak(fs_os, 2400.0, 0.80),
            pad_bp: Biquad::bandpass_peak(fs_os, spec.pad_click_hz, 2.4),
            rod_bp: Biquad::bandpass_peak(fs_os, 2800.0, 3.2),
            fl_jit_lp,
            gr_jit_lp,
            ambience: StageAmbience::new(fs_out),
            active: false,
            releasing: false,
            note: spec.note_min + 12.0,
            target_note: spec.note_min + 12.0,
            velocity: 0.8,
            env: 0.0,
            attack_rate: 1.0 / (0.025 * fs_os),
            release_rate: 1.0 / (0.068 * fs_os),
            click_env: 0.0,
            portamento_coeff: 1.0 - (-1.0 / (0.010 * fs_os)).exp(),
            vib_phase: 0.0,
            vib_wander: 0.5,
            fl_phase: 0.0,
            gr_phase: 0.0,
            expr_smooth: 0.72,
            comp_env: 0.0,
            energy: 0.0,
            wet_tail_env: 0.0,
            x: tune_x(kind),
            rad: [Biquad::bypass(); 6],
            rad_shelf: Biquad::bypass(),
            rad_on: false,
            lvl_gain: 1.0,
            zc_lp1: Biquad::bypass(),
            zc_lp2: Biquad::bypass(),
            zc_prev: 0.0,
            zc_n: 0.0,
            zc_pk: 0.0,
            zc_arm: false,
            tune_c: 0.0,
            tune_mem: [0.0; 128],
            f0_now: 220.0,
            trans: 0.0,
            trans_rate: 0.0,
            trans_depth: 0.0,
            burst: 0.0,
            throat_bp: Biquad::bandpass_peak(fs_os, spec.reed_f_hz * 0.42, 2.5),
            mute_lp: OnePole::new(),
            side_dl: DelayLine::new(2048),
            side_lp: OnePole::new(),
            wear: Wear::default(),
            wl: [0.0; 5],
            w_cents: 0.0,
            w_leak: 0.0,
            w_leak_s: 0.0,
            rel_scale: 1.0,
            rad_scale: 1.0,
            kick: 0.0,
            kick_rate: 0.0,
            on_lp: OnePole::new(),
            hole_lp: Biquad::bypass(),
            pb_s: 0.0,
            stub_lp: OnePole::new(),
            vt_w: 0.0,
            u_prev: 0.0,
            bore2: DelayLine::new(2048),
            t1m: 0.0,
            t2m: 0.0,
            ov: 0.0,
            ov_decay: 0.999,
            q_dl: DelayLine::new(2048),
            q_lp: OnePole::new(),
            q_hp: OnePole::new(),
            q_fb: 0.0,
            q_rad: 0.0,
        }
        .init()
    }

    fn init(mut self) -> Self {
        self.mute_lp.set_cutoff(self.fs_os, 900.0);
        self.side_lp.set_cutoff(self.fs_os * 0.5, 5200.0);
        self.rebuild_rad(1.0);
        self
    }

    /// Static part of the fitted radiation chain (tone-hole lattice / bell / body sections).
    fn rebuild_rad(&mut self, scale: f64) {
        self.rad_on = false;
        for i in 0..6 {
            let (f, q, g) = (self.x[3 * i], self.x[3 * i + 1], self.x[3 * i + 2]);
            self.rad[i].set_coeffs_from(if g.abs() > 1e-9 {
                self.rad_on = true;
                Biquad::peaking(self.fs_os, (f * scale).clamp(30.0, 20000.0), q.clamp(0.3, 8.0), g)
            } else {
                Biquad::bypass()
            });
        }
    }

    pub(crate) fn set_x(&mut self, i: usize, v: f64) {
        if i < NX {
            self.x[i] = v;
            self.rebuild_rad(1.0);
        }
    }

    pub(crate) fn set_wear(&mut self, w: Wear) {
        self.wear = w;
        for (i, d) in [WearDomain::Tuning, WearDomain::Exciter, WearDomain::Loss, WearDomain::Noise, WearDomain::Structure]
            .into_iter()
            .enumerate()
        {
            self.wl[i] = w.level(d);
        }
        self.wear_note(self.target_note);
    }

    /// Per-tone-hole condition: the same pad leaks and the same hole is out of tune every time.
    fn wear_note(&mut self, note: f64) {
        if self.wear.is_mint() {
            self.w_cents = 0.0;
            self.w_leak = 0.0;
            return;
        }
        let spec = self.kind.spec();
        let n = note.round().clamp(0.0, 127.0) as u32;
        let low = (1.0 - (note - spec.note_min) / 14.0).clamp(0.0, 1.0);
        self.w_cents = self.wl[0] * 14.0 * self.wear.part_gauss(n, 1)
            - self.wl[4] * (6.0 + 8.0 * self.wear.part(900, 2).abs());
        self.w_leak = self.wl[2] * (0.006 + 0.03 * low) * (0.4 + 0.6 * self.wear.part(n, 3).abs())
            + 0.05 * self.wear.fault(n, 4, WearDomain::Loss, 0.25);
    }

    fn breaks(&self) -> f64 {
        match self.kind {
            ReedKind::SopranoSax => 72.5,
            ReedKind::AltoSax => 65.5,
            ReedKind::TenorSax => 60.5,
            ReedKind::BaritoneSax => 53.5,
            ReedKind::Oboe => 73.5,
            ReedKind::EnglishHorn => 66.5,
            ReedKind::Bassoon => 53.5,
            ReedKind::Contrabassoon => 41.5,
            _ => self.kind.spec().break_note + 0.5,
        }
    }

    pub fn note_on(&mut self, note: f64, velocity: f64, p: &ReedParams) {
        let spec = self.kind.spec();
        if !self.active {
            self.bore_delay.clear();
            self.bore2.clear();
            self.q_dl.clear();
            self.q_lp.reset();
            self.q_hp.reset();
            self.stub_lp.reset();
            self.visco_lp.reset();
            self.bell_lp.reset();
            self.cone_ap.reset();
            self.cone_hp.reset();
            self.dc_loop.reset();
            self.vent_hp.reset();
            self.asym_lp.reset();
            self.asym_dc.reset();
            self.asym_hp.reset();
            self.rad_hp.reset();
            self.rad_hp_cl.reset();
            self.expr_lp.reset();
            self.eq_update_ctr = 0;
            self.f1.reset();
            self.f2.reset();
            self.f3_shelf.reset();
            self.decimator.reset();
            if spec.bore == BoreType::Cylindrical {
                self.reed_h = 0.95;
                self.reed_v = 0.0;
                self.reed_a = 0.0;
                self.dp_prev = 0.0;
                self.env = 0.02;
            } else {
                self.reed_h = 0.75;
                self.reed_v = -8.0;
                self.reed_a = 0.0;
                self.dp_prev = 0.25;
                self.env = 0.05;
            }
            self.expr_smooth = p.expression.clamp(0.0, 1.0);
            self.note = note;
            self.pb_s = p.pitch_bend + p.note_bend;
            self.energy = 0.0;
            self.zc_lp1.reset();
            self.zc_lp2.reset();
            self.zc_prev = 0.0;
            self.zc_pk = 0.0;
            self.zc_arm = false;
            self.zc_n = 0.0;
            self.rad_shelf.reset();
            self.hole_lp.reset();
            for b in &mut self.rad {
                b.reset();
            }
            self.throat_bp.reset();
            self.mute_lp.reset();
            self.trans = 0.0;
            self.env = 0.0;
            // tongued accent: a pressure surplus lasting a few periods gets a long air column moving
            self.ov = 1.0;
            self.ov_decay = (-midi_to_hz(note) / (5.0 * self.fs_os)).exp();
            // slap tongue: the reed is pulled off the lay and snaps back
            let slap = p.slap.clamp(0.0, 1.0);
            self.reed_h += 0.9 * slap;
            self.reed_v -= 6000.0 * slap;
            self.burst = (self.x[29] * (0.4 + 1.2 * p.tongue.clamp(0.0, 1.0)) * (0.3 + 0.7 * velocity.clamp(0.05, 1.0))
                + 0.25 * slap)
                * 1.0;
        }
        self.tune_c = self.tune_mem[note.round().clamp(0.0, 127.0) as usize] as f64;
        self.wear_note(note);
        self.rel_scale = 1.0;
        let tg = p.tongue.clamp(0.0, 1.0);
        self.kick = (self.x[25] * (0.25 + 0.75 * velocity.clamp(0.05, 1.0)) * (0.5 + tg)).min(0.98);
        self.kick_rate = self.kick / ((0.0075 - 0.005 * tg) * self.fs_os);
        self.active = true;
        self.releasing = false;
        self.wet_tail_env = 1.0;
        self.target_note = note;
        self.velocity = velocity.clamp(0.05, 1.0);
        self.click_env = p.key_click.clamp(0.0, 1.0) * (0.5 + 0.5 * self.velocity);

        let stacc = p.staccato.clamp(0.0, 1.0);
        let vel_t = (1.0 - self.velocity).clamp(0.0, 1.0);
        let _ = spec;
        // tongued (hard) vs breath (soft) attack: velocity sets how fast the mouth pressure arrives
        let atk_s = 0.001
            * (self.x[23] + (self.x[24] - self.x[23]) * vel_t * vel_t)
            * (1.0 - 0.45 * stacc)
            * (1.6 - 1.2 * p.tongue.clamp(0.0, 1.0));
        self.attack_rate = 1.0 / (atk_s.max(0.006) * self.fs_os);
        let rel_s = 0.068 - 0.030 * stacc;
        self.release_rate = 1.0 / (rel_s.max(0.022) * self.fs_os);
        self.portamento_coeff =
            1.0 - (-1.0 / ((p.portamento_ms.max(2.0) * 0.001) * self.fs_os)).exp();
    }

    pub fn glide_to(&mut self, note: f64, p: &ReedParams) {
        if self.active && !self.releasing {
            let old = self.target_note;
            self.tune_mem[old.round().clamp(0.0, 127.0) as usize] = self.tune_c as f32;
            self.tune_c = self.tune_mem[note.round().clamp(0.0, 127.0) as usize] as f64;
            self.wear_note(note);
            // fingers pass through cross-fingered states; crossing the register break takes longer
            let br = self.breaks();
            let crossing = (old - br) * (note - br) < 0.0;
            let wide = ((note - old).abs() / 12.0).min(1.0);
            self.trans = 1.0;
            self.trans_depth = (0.10 + 0.10 * wide + if crossing { 0.16 } else { 0.0 }) * (0.5 + 1.4 * p.pad_noise.clamp(0.0, 1.0));
            self.trans_rate = 1.0 / ((if crossing { 0.034 } else { 0.020 }) * self.fs_os);
            self.target_note = note;
            self.click_env = p.key_click.clamp(0.0, 1.0) * 0.85;
            self.portamento_coeff =
                1.0 - (-1.0 / ((p.portamento_ms.max(2.0) * 0.001) * self.fs_os)).exp();
        }
    }

    pub fn note_off(&mut self) {
        if self.active {
            self.releasing = true;
        }
    }

    #[inline]
    pub fn process_stereo(&mut self, p: &ReedParams) -> (f32, f32) {
        if !self.active && self.energy < 1e-6 && self.wet_tail_env < 1e-5 {
            return (0.0, 0.0);
        }
        let mut mono = if self.active || self.energy >= 1e-6 {
            let s0 = self.tick_os(p);
            let s1 = self.tick_os(p);
            self.decimator.decimate(s0, s1) * p.volume
        } else {
            0.0
        };

        let comp = p.compression.clamp(0.0, 1.0);
        if comp > 1e-4 && mono != 0.0 {
            self.comp_env = self.comp_env * 0.996 + mono.abs() * 0.004;
            let thresh = 0.18;
            let makeup = 1.0 + 0.28 * comp;
            if self.comp_env > thresh {
                let ratio = 1.0 + 2.8 * comp;
                let gain = (thresh / self.comp_env).powf(1.0 - 1.0 / ratio);
                mono *= gain * makeup;
            } else {
                mono *= makeup;
            }
        }

        self.ambience.amount = (p.ambience * self.x[56]).min(1.0);
        self.ambience.room_size = p.room_size;
        self.ambience.mic_spread = 1.02 * p.mic_spread.clamp(0.0, 1.0);
        self.ambience.source_distance = p.distance.clamp(0.0, 1.0);
        self.ambience.source_angle = p.angle.clamp(-1.0, 1.0);
        self.ambience.update();
        let (al, ar) = self.ambience.process_stereo(mono, mono);
        // lateral early field: the bell and the open holes reach a spaced pair by different paths
        self.side_dl.write(mono);
        let sd = self.side_lp.process(
            0.6 * (self.side_dl.read_linear(447.0) - self.side_dl.read_linear(725.0))
                + 0.4 * (self.side_dl.read_linear(1090.0) - self.side_dl.read_linear(1531.0)),
        ) * self.x[26] * p.mic_spread;
        // the pair is never perfectly symmetric about the player
        let (al, ar) = (al + sd, ar - 0.8 * sd);
        self.wet_tail_env = self.wet_tail_env * 0.9992 + (al.abs() + ar.abs()) * 0.0008;
        (soft_limit(al as f32), soft_limit(ar as f32))
    }

    #[inline]
    fn tick_os(&mut self, p: &ReedParams) -> f64 {
        let spec = self.kind.spec();
        let dt = 1.0 / self.fs_os;
        let half_dt = 0.5 * dt;
        let q_dt2 = 0.25 * dt * dt;

        // 1. Envelopes & modulations
        if self.releasing {
            self.env = (self.env - self.release_rate * self.rel_scale * (0.35 + 0.65 * self.env)).max(0.0);
        } else {
            // tongue release (a few ms, up to the pressure held behind the tongue), then the breath
            let r = if self.env < self.kick { self.kick_rate } else { self.attack_rate };
            self.env = (self.env + r).min(1.0);
        }
        self.click_env *= 0.9992;
        self.expr_smooth += 0.002 * ((p.expression + 0.3 * p.pressure).clamp(0.0, 1.0) - self.expr_smooth);
        self.trans = (self.trans - self.trans_rate).max(0.0);
        self.w_leak_s += 0.0005 * (self.w_leak - self.w_leak_s);
        self.burst *= 0.9993;
        let e = self.expr_smooth;

        let n_raw = self.noise.next();
        self.vib_wander += TWO_PI * 0.55 / self.fs_os;
        if self.vib_wander >= TWO_PI {
            self.vib_wander -= TWO_PI;
        }
        let vib_r = p.vibrato_rate.max(0.1) * (1.0 + 0.06 * self.vib_wander.sin());
        self.vib_phase += TWO_PI * vib_r / self.fs_os;
        if self.vib_phase >= TWO_PI {
            self.vib_phase -= TWO_PI;
        }
        let vib_sin = self.vib_phase.sin();

        // Stochastic Flutter Tongue (~28.5 Hz Bass Clarinet / ~30.5 Hz others +/-9%)
        let fl_amt = p.flutter_tongue.clamp(0.0, 1.0);
        let fl_jit = self.fl_jit_lp.process(n_raw).clamp(-1.0, 1.0);
        let f_fl_base = if self.kind == ReedKind::BassClarinet {
            28.5
        } else if spec.bore == BoreType::Conical && spec.reed == ReedType::SingleReed {
            29.3
        } else {
            30.5
        };
        let f_fl = f_fl_base * p.flutter_rate * (1.0 + 0.09 * fl_jit);
        self.fl_phase += TWO_PI * f_fl / self.fs_os;
        if self.fl_phase >= TWO_PI {
            self.fl_phase -= TWO_PI;
        }
        let fl_wave = (0.5 - 0.5 * self.fl_phase.cos()).powf(1.3);
        let fl_centered = fl_wave - 0.453; // exact zero-mean for (0.5 - 0.5*cos)^1.3
        let fl_depth = if self.kind == ReedKind::BassClarinet {
            0.24
        } else if spec.reed == ReedType::DoubleReed {
            0.11
        } else if spec.bore == BoreType::Conical {
            0.22
        } else {
            0.42
        };
        let fl_mod = 1.0 - fl_depth * fl_amt * fl_centered;

        // Stochastic Sax / Clarinet Growl (~84 Hz +/-6%)
        let gr_amt = p.growl.clamp(0.0, 1.0);
        let gr_jit = self.gr_jit_lp.process(n_raw).clamp(-1.0, 1.0);
        let f_gr = p.growl_freq.clamp(45.0, 160.0) * (1.0 + 0.06 * gr_jit);
        self.gr_phase += TWO_PI * f_gr / self.fs_os;
        if self.gr_phase >= TWO_PI {
            self.gr_phase -= TWO_PI;
        }
        let gr_sig = 0.65 * self.gr_phase.sin() + 0.35 * (2.0 * self.gr_phase).sin();
        let gr_depth = if self.kind == ReedKind::BassClarinet {
            0.20
        } else if spec.reed == ReedType::DoubleReed {
            0.12
        } else if spec.bore == BoreType::Conical {
            0.24
        } else {
            0.28
        };
        let gr_mod = 1.0 + gr_depth * gr_amt * gr_sig;

        // 2. Pitch & exact bore delay
        self.note += self.portamento_coeff * (self.target_note - self.note);
        let pc = ((self.note.round() as i32).rem_euclid(12)) as usize;
        let vt = p.vibrato_type.clamp(0.0, 1.0);
        let vib_amp = 1.0 + (1.0 - vt) * (p.vibrato_depth / 24.0).min(2.0) * 0.10 * self.env * vib_sin;
        let cents = p.micro_tuning_cents[pc]
            + p.vibrato_depth * self.env * vib_sin * (0.2 + 0.8 * vt)
            + self.w_cents
            - 7.0 * p.alt_fingering
            - 60.0 * self.trans * self.trans_depth * (1.0 - self.trans)
            + fl_amt * 4.5 * fl_centered
            + gr_amt * 5.0 * gr_sig;
        let tune_ratio = (p.tuning_hz / 440.0).clamp(0.9, 1.1);
        self.pb_s += 0.002 * (p.pitch_bend + p.note_bend - self.pb_s);
        let f0 = (midi_to_hz(self.note + self.pb_s + cents / 100.0) * tune_ratio)
            .clamp(24.0, 2600.0);

        // 3. Bore reflection (Cylindrical half-period inverting vs Conical full-period + tracking HP)
        self.f0_now = f0;
        let tc = self.tune_c.exp();
        let emb = (p.embouchure + p.timbre - 0.5).clamp(0.0, 1.0);
        let f_r_eff = spec.reed_f_hz * (0.85 + 0.30 * emb) * 2f64.powf(0.6 * (p.reed_strength - 0.5)) * (1.0 - 0.22 * self.wl[1]) * self.x[32];
        let reed_q = spec.reed_q * (1.0 - 0.3 * self.wl[1]) * self.x[33];
        let p_close = spec.p_close * (1.0 + 0.3 * (p.reed_strength - 0.5));
        let zeta = spec.zeta * (1.0 + 0.5 * (p.reed_position - 0.5)) * self.x[36];
        let g_ref = spec.g_ref
            * (1.0 - self.w_leak_s - 0.012 * p.alt_fingering - 0.02 * p.bell_mute)
            * (1.0 - self.trans_depth * self.trans * (1.0 - self.trans) * 2.0);
        if (self.eq_update_ctr & 31) == 0 {
            let bs = 2f64.powf(p.bore_scale - 0.5) * (1.0 - 0.3 * self.wl[4]);
            self.visco_lp.set_cutoff(self.fs_os, spec.visco_fc * bs);
            self.on_lp.set_cutoff(self.fs_os, (3.0 * f0).min(0.3 * self.fs_os));
            self.stub_lp.set_cutoff(self.fs_os, (self.x[42] * bs).min(0.4 * self.fs_os));
            self.q_lp.set_cutoff(self.fs_os, (self.x[42] * bs).min(0.4 * self.fs_os));
            let zf = f0.min(0.2 * self.fs_os);
            // vocal tract tuned to the note: a series resonance on the mouth side of the reed
            self.throat_bp.set_coeffs_from(Biquad::bandpass_peak(self.fs_os, zf, self.x[41]));
            self.zc_lp1.set_coeffs_from(Biquad::bandpass_peak(self.fs_os, zf, 2.0));
            self.zc_lp2.set_coeffs_from(Biquad::lowpass(self.fs_os, zf, 0.7));
            let sc = 2f64.powf(p.formant_shift - 0.5 + 0.5 * (0.5 - p.bore_scale))
                * (1.0 - 0.06 * p.alt_fingering)
                * (1.0 + 0.04 * self.wl[4] * self.wear.part(901, 5));
            if sc != self.rad_scale {
                self.rad_scale = sc;
                self.rebuild_rad(sc);
            }
            let mid = 0.5 * (spec.note_min + spec.note_max);
            let sg = self.x[19] * (e - 0.75) + self.x[20] * (self.note - mid) / 12.0;
            self.rad_shelf.set_coeffs_from(if sg.abs() > 1e-9 {
                Biquad::high_shelf(self.fs_os, self.x[18] * sc, 0.7, sg.clamp(-30.0, 30.0))
            } else {
                Biquad::bypass()
            });
            if self.x[46] > 0.0 {
                self.hole_lp.set_coeffs_from(Biquad::lowpass(self.fs_os, (self.x[46] * sc).clamp(200.0, 20000.0), 0.7071));
            }
            let (de, dn) = (e - 0.75, (self.note - mid) / 12.0);
            // loudness law: breath (saturating towards ff) and register, low-order in dB
            self.lvl_gain = 10f64.powf(0.05 * (self.x[34] + (self.x[28] + self.x[54] * de) * de + (self.x[45] + self.x[55] * dn) * dn));
        }
        let ob = p.overblow.clamp(0.0, 1.0);

        let (r_th_bump, r_cl, r_alt, r_low) =
            if spec.bore == BoreType::Cylindrical && spec.break_note > 0.0 {
                let bn = spec.break_note;
                let th_d = (self.note - bn) / 1.9;
                let r_th = (-0.5 * th_d * th_d).exp();
                let r_c = smoothstep((self.note - (bn + 3.5)) / 6.5);
                let r_a = smoothstep((self.note - (bn + 10.0)) / 5.0);
                let r_l = smoothstep(((bn - 9.0) - self.note) / 8.0);
                (r_th, r_c, r_a, r_l)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };

        if spec.bore == BoreType::Cylindrical && (self.eq_update_ctr & 31) == 0 {
            let bell_fc_eff =
                spec.bell_fc * (0.85 + 0.22 * e) * (1.0 - 0.42 * r_low + 0.45 * r_cl);
            self.bell_lp.set_cutoff(self.fs_os, bell_fc_eff);
            self.asym_lp.set_cutoff(self.fs_os, 3800.0 + 2800.0 * r_cl);
            let (lp_base, lp_span, f2_ed, f3_ed) = match self.kind {
                ReedKind::EbClarinet => (135.0, 11200.0, 9.0, 16.0),
                ReedKind::BassClarinet => (3000.0, 1800.0, 5.5, 8.5),
                _ => (115.0, 9200.0, 9.0, 16.0),
            };
            let expr_fc = (lp_base + lp_span * e.powf(3.2))
                * (1.0 + 2.2 * r_cl)
                * if self.kind == ReedKind::BassClarinet {
                    1.0 - 0.14 * p.sub_tone.clamp(0.0, 1.0)
                } else {
                    1.0
                };
            self.expr_lp.set_cutoff(self.fs_os, expr_fc);
            let e_delta = e - 0.756;
            self.f2.set_coeffs_from(Biquad::peaking(
                self.fs_os,
                spec.f2.0,
                spec.f2.1,
                spec.f2.2 + f2_ed * e_delta,
            ));
            self.f3_shelf.set_coeffs_from(Biquad::high_shelf(
                self.fs_os,
                spec.f3_shelf.0,
                spec.f3_shelf.1,
                spec.f3_shelf.2 + f3_ed * e_delta,
            ));
        }
        if spec.bore == BoreType::Conical
            && spec.reed == ReedType::SingleReed
            && (self.eq_update_ctr & 31) == 0
        {
            let bell_fc_eff = spec.bell_fc * self.x[53] * (0.88 + 0.16 * e);
            self.bell_lp.set_cutoff(self.fs_os, bell_fc_eff);
            self.q_hp.set_cutoff(self.fs_os, bell_fc_eff);
            let (lp_base, lp_span, lp_pow, f2_slope, f3_slope) = match self.kind {
                ReedKind::SopranoSax => (420.0, 36000.0, 2.8, 9.5, 18.0),
                ReedKind::AltoSax => (320.0, 34000.0, 2.9, 10.5, 19.5),
                ReedKind::TenorSax => (360.0, 30000.0, 2.7, 7.0, 13.0),
                ReedKind::BaritoneSax => (340.0, 26000.0, 2.6, 5.0, 8.5),
                _ => (360.0, 30000.0, 2.7, 7.0, 13.0),
            };
            let sub_ex = (p.sub_tone.clamp(0.0, 1.0) - 0.30).max(0.0);
            let sub_warm = 1.0 - 0.78 * sub_ex;
            let expr_fc = ((lp_base + lp_span * e.powf(lp_pow)) * sub_warm).max(250.0);
            self.expr_lp.set_cutoff(self.fs_os, expr_fc);
            let e_delta = e - 0.75;
            self.f2.set_coeffs_from(Biquad::peaking(
                self.fs_os,
                spec.f2.0,
                spec.f2.1,
                spec.f2.2 + f2_slope * e_delta - 1.5 * sub_ex,
            ));
            self.f3_shelf.set_coeffs_from(Biquad::high_shelf(
                self.fs_os,
                spec.f3_shelf.0,
                spec.f3_shelf.1,
                spec.f3_shelf.2 + f3_slope * e_delta - 5.5 * sub_ex,
            ));
        }
        if spec.bore == BoreType::Conical
            && spec.reed == ReedType::DoubleReed
            && (self.eq_update_ctr & 31) == 0
        {
            let (bell_b, bell_s, lp_b, lp_s, lp_p, f2_s, f3_s, f4_hz, f4_q, f4_es) = match self.kind {
                ReedKind::Oboe => (0.958, 0.300, 1520.0, 7139.0, 2.49, 6.48, -5.83, 1688.8, 1.282, 0.448),
                ReedKind::EnglishHorn => (0.926, 0.168, 1520.0, 27620.0, 3.17, 5.67, 0.94, 1956.3, 0.500, 0.495),
                ReedKind::Bassoon => (0.905, 0.157, 410.0, 1000.0, 2.50, 3.40, 14.76, 1551.7, 1.053, 0.214),
                ReedKind::Contrabassoon => (0.783, 0.195, 270.0, 13601.0, 1.41, -4.00, 22.55, 1378.4, 1.277, 0.178),
                _ => (0.92, 0.16, 1520.0, 8000.0, 2.5, 4.0, 6.0, 1700.0, 1.0, 0.30),
            };
            let bell_fc_eff = spec.bell_fc * self.x[53] * (bell_b + bell_s * e);
            self.bell_lp.set_cutoff(self.fs_os, bell_fc_eff);
            self.q_hp.set_cutoff(self.fs_os, bell_fc_eff);
            self.expr_lp.set_cutoff(self.fs_os, (lp_b + lp_s * e.powf(lp_p)).max(200.0));
            let e_delta = e - 0.75;
            self.f2.set_coeffs_from(Biquad::peaking(
                self.fs_os,
                spec.f2.0,
                spec.f2.1,
                spec.f2.2 + f2_s * e_delta,
            ));
            self.f3_shelf.set_coeffs_from(Biquad::high_shelf(
                self.fs_os,
                spec.f3_shelf.0,
                spec.f3_shelf.1,
                spec.f3_shelf.2 + f3_s * e_delta,
            ));
            self.asym_hp.set_coeffs_from(Biquad::lowpass(
                self.fs_os,
                (f4_hz * (1.0 + f4_es * e_delta)).clamp(250.0, 18000.0),
                f4_q,
            ));
        }
        self.eq_update_ctr = self.eq_update_ctr.wrapping_add(1);

        let (p_bell_in, p_bell, p_minus) = match spec.bore {
            BoreType::Cylindrical => {
                let w0 = TWO_PI * f0 / self.fs_os;
                let r_dc = (1.0 - TWO_PI * spec.dc_loop_hz / self.fs_os).clamp(0.95, 0.9999);
                let d_dc = if w0 > 1e-6 {
                    let phi_num = w0.sin().atan2(1.0 - w0.cos());
                    let phi_den = (r_dc * w0.sin()).atan2(1.0 - r_dc * w0.cos());
                    (phi_den - phi_num) / w0
                } else {
                    0.0
                };
                let r_ratio = f0 / f_r_eff;
                let d_reed = (r_ratio / reed_q)
                    .atan2((1.0 - r_ratio * r_ratio).max(0.05))
                    / w0.max(1e-6);
                let d_filt = (self.visco_lp.phase_delay(self.fs_os, f0)
                    + self.bell_lp.phase_delay(self.fs_os, f0)
                    + 0.18 * d_dc
                    + (0.23 + 1.26 * r_ratio.min(0.265)) * d_reed
                    + 1.45 * (0.756 - e) * (self.fs_os / 96000.0))
                .max(0.0);
                let d_bore = (self.fs_os / (2.0 * f0) * tc - d_filt).clamp(3.0, 4080.0);
                let p_bell_in = self.bore_delay.read_cubic(d_bore);
                let p_bell = self.bell_lp.process(p_bell_in);
                let p_visco = self.visco_lp.process(p_bell);
                let mut p_minus = self.dc_loop.process(-p_visco) * g_ref;
                if ob > 1e-4 {
                    let v_tap = self
                        .vent_hp
                        .process(self.bore_delay.read_cubic((d_bore / 3.0).max(4.0)));
                    p_minus -= ob * 0.24 * v_tap;
                }
                (p_bell_in, p_bell, p_minus)
            }
            BoreType::Conical => {
                // Truncated cone as two cylinders in parallel at the reed (Dalmont/Kergomard):
                // the air column and a short stub of the missing apex length. Resonances are
                // exactly harmonic and the pressure is a Helmholtz pulse whose width is the
                // stub's share of the period, which puts the cone's spectral zeros at
                // multiples of c / 2 x1.
                let per = self.fs_os / f0 * tc;
                let k2 = (self.fs_os / self.x[37]).max(3.0);
                let d2 = k2.min(self.x[39] * per);
                // the fundamental's share of the junction impedance falls as sin^2(pi beta): the
                // player's vocal tract makes up the difference on low notes
                self.vt_w = (std::f64::consts::PI * d2 / per).cos().powi(2);
                let d_filt = self.visco_lp.phase_delay(self.fs_os, f0) + self.bell_lp.phase_delay(self.fs_os, f0);
                let d1 = (per - d2 - d_filt).clamp(4.0, 4080.0);
                let p_bell_in = self.bore_delay.read_cubic(d1);
                let p_vented = if ob > 1e-4 && d1 > 0.5 * per + 4.0 {
                    // octave vent: half a period earlier in the column cancels the fundamental
                    let v_tap = self.bore_delay.read_cubic(d1 - 0.5 * per);
                    (1.0 - 0.46 * ob) * p_bell_in + 0.46 * ob * v_tap
                } else {
                    p_bell_in
                };
                let p_bell = self.bell_lp.process(p_vented);
                self.t1m = -g_ref * self.visco_lp.process(p_bell);
                let d2r = (d2 - self.stub_lp.phase_delay(self.fs_os, f0)).max(2.0);
                // the apex volume is spread over mouthpiece chamber and neck taper, not one length
                let (da, db) = ((d2r * (1.0 - self.x[50])).max(2.0), d2r * (1.0 + self.x[50]));
                self.t2m = -self.x[38] * self.stub_lp.process(0.5 * (self.bore2.read_cubic(da) + self.bore2.read_cubic(db)));
                self.q_fb = self.x[48] * self.x[38] * self.q_lp.process(0.5 * (self.q_dl.read_cubic(da) + self.q_dl.read_cubic(db)));
                (p_bell_in, p_bell, self.t1m + self.t2m)
            }
        };

        // multiphonic / half-hole: a partly open hole adds a second, inharmonic reflection
        let d_gen = self.fs_os / f0 * if spec.bore == BoreType::Cylindrical { 0.5 } else { 1.0 };
        let p_minus = if p.multiphonic > 1e-4 || p.half_hole > 1e-4 {
            p_minus - 0.34 * p.multiphonic.min(1.0) * self.bore_delay.read_linear((d_gen * 0.618).max(4.0))
                - 0.16 * p.half_hole.min(1.0) * self.bore_delay.read_linear((d_gen * 0.36).max(4.0))
        } else {
            p_minus
        };

        // 4. 2-Pass Tustin Inward-Striking Cane Reed + Exact Citardauq ZDF Bernoulli Solver
        let p_m = if spec.bore == BoreType::Cylindrical {
            spec.p_close
                * (0.48 + 0.50 * e.powf(0.85))
                * (0.86 + 0.14 * self.velocity)
                * self.env
                * fl_mod
                * gr_mod
        } else {
            // from just above threshold (round, dark) into the beating regime (bright)
            spec.p_close
                * (self.x[27] + (self.x[35] - self.x[27]) * e.powf(self.x[43]))
                * (0.90 + 0.10 * self.velocity)
                * self.env
                * fl_mod
                * gr_mod
        };
        // never blow below the speaking threshold: pp is a quieter, darker note, not a dead one
        let p_m = if spec.bore == BoreType::Cylindrical {
            (p_m * self.x[35]).max(spec.p_close * (self.x[27] + 0.1 * e) * self.env * fl_mod * gr_mod)
        } else {
            p_m
        };
        self.ov *= self.ov_decay;
        let p_m = (p_m * (vib_amp + self.x[30] * self.ov)).min((p_m * vib_amp).max(0.98 * spec.p_close)) - (if spec.bore == BoreType::Cylindrical { 8.0 * (p.throat - 0.5) } else { 2.0 * p.throat * self.x[40] * self.vt_w })
                * self.throat_bp.process(self.u_prev);
        let sub_tone = if spec.reed == ReedType::SingleReed {
            p.sub_tone.clamp(0.0, 1.0)
        } else {
            ((p.sub_tone - 0.30) / 0.70).clamp(0.0, 1.0)
        };
        let breath_n = self.breath_bp.process(n_raw);
        let pre_noise = breath_n * 0.055 * p.breath_noise * sub_tone * (1.0 - 0.6 * e) * p_m.max(0.0).sqrt();

        let w_r = TWO_PI * f_r_eff;
        let w_r2 = w_r * w_r;
        let alpha = 0.5 * w_r / reed_q;
        let k_wall = if spec.reed == ReedType::DoubleReed { 55.0 } else { 26.0 };
        let s_r = 0.007 / w_r;
        let h_leak = sub_tone * 0.045 * (1.0 - e) * (1.0 - e);
        let lay2 = (spec.lay_eps * self.x[51]).powi(2);

        // junction: one tube (p = 2p- + u) or two in parallel (p = p1- + p2- + u/2)
        let (kq, p_in) = if spec.bore == BoreType::Cylindrical { (1.0, 2.0 * p_minus) } else { (0.5, p_minus) };
        let v_hist = self.reed_v + half_dt * self.reed_a;
        let h_pred = self.reed_h + half_dt * (self.reed_v + v_hist);

        let mut dp = self.dp_prev;
        let mut h_est = self.reed_h;
        let mut a_new = self.reed_a;
        let mut v_new = self.reed_v;
        let mut h_new = self.reed_h;
        let mut u_bern = 0.0;
        let mut u_reed = 0.0;

        for _ in 0..2 {
            let k_eff = if h_est < 0.0 { 1.0 + k_wall } else { 1.0 };
            let denom = 1.0 + alpha * dt + q_dt2 * w_r2 * k_eff;
            a_new = (w_r2 * (1.0 - dp / p_close - k_eff * h_pred) - 2.0 * alpha * v_hist)
                / denom;
            v_new = v_hist + half_dt * a_new;
            h_new = h_pred + q_dt2 * a_new;
            h_est = h_new;

            let h_smooth = 0.5 * (h_new + (h_new * h_new + lay2).sqrt());
            let h_eff = if (spec.slit_gamma - 1.0).abs() < 1e-4 {
                h_smooth + h_leak
            } else {
                h_smooth.powf(spec.slit_gamma) + h_leak
            };
            let g = (zeta * h_eff).max(0.0);
            u_reed = -s_r * v_new;
            let g = g * kq;
            let g2 = g * g;
            let p_eq = p_m - p_in - kq * u_reed + pre_noise;
            let p_abs = p_eq.abs();
            // Cancellation-free Citardauq ZDF Bernoulli + staple vortex loss R_v
            let disc = (g2 * g2 + 4.0 * g2 * (1.0 + g2 * spec.r_vortex) * p_abs).sqrt();
            let u_k = p_eq.signum() * (2.0 * g2 * p_abs) / (g2 + disc + 1e-18);
            dp = p_eq - u_k;
            u_bern = u_k / kq;
        }

        self.reed_a = a_new.clamp(-1e8, 1e8);
        self.reed_v = v_new.clamp(-2e4, 2e4);
        self.reed_h = h_new.clamp(-0.6, 2.0);
        self.dp_prev = dp.clamp(-6.0, 6.0);
        self.u_prev = u_bern + u_reed;

        let gr_inj = if spec.reed == ReedType::DoubleReed { 0.014 } else { 0.030 };
        let p_mp = if spec.bore == BoreType::Cylindrical {
            let p_plus_raw = p_minus + u_bern + u_reed + gr_inj * gr_amt * gr_sig * self.env;
            let p_plus = 4.0 * (p_plus_raw / 4.0).tanh();
            self.bore_delay.write(p_plus);
            p_plus + p_minus
        } else {
            let pj = p_in + kq * (u_bern + u_reed) + gr_inj * gr_amt * gr_sig * self.env;
            let pj = 4.0 * (pj / 4.0).tanh();
            self.bore_delay.write(pj - self.t1m);
            self.bore2.write(pj - self.t2m);
            // The wave the flow launches into the cone. The stub stands in for the apex air mass
            // and gives harmonic resonances, but its echo (1 + R2) combs the column wave at
            // multiples of c / 2 x1; a cone has no such zeros, so the echo is taken out again.
            let q = (pj - self.t1m + self.q_fb).clamp(-64.0, 64.0);
            self.q_dl.write(q);
            self.q_rad = q - self.q_hp.process(q);
            pj
        };

        // Pitch servo: the player listens and lips the note into tune. Period from the
        // zero crossings of the mouthpiece fundamental; integral correction of the air column.
        let zl = self.zc_lp2.process(self.zc_lp1.process(p_mp));
        self.zc_n += 1.0;
        self.zc_pk = (self.zc_pk * 0.99995).max(zl.abs());
        if zl < -0.3 * self.zc_pk {
            self.zc_arm = true;
        }
        if self.zc_arm && self.zc_prev <= 0.0 && zl > 0.0 {
            let frac = zl / (zl - self.zc_prev);
            let period = self.zc_n - frac;
            self.zc_n = frac;
            self.zc_arm = false;
            let err = (period * f0 / self.fs_os).ln();
            if !self.releasing && self.env > 0.9 && self.trans <= 0.0 && err.abs() < 0.30 && p.overblow < 0.05 {
                self.tune_c = (self.tune_c - err * (self.x[31] + 0.3 * (err.abs() * 100.0).min(1.0))).clamp(-0.3, 0.3);
            }
        }
        self.zc_prev = zl;

        // 5. Radiation + 3-register Clarinet even-harmonic emergence + formant bank
        let mut rad_in = match spec.bore {
            BoreType::Cylindrical => p_bell_in - p_bell + 0.22 * p_mp,
            BoreType::Conical => {
                let mp_mix = match self.kind {
                    ReedKind::Oboe => 0.0019,
                    ReedKind::EnglishHorn => 0.0014,
                    ReedKind::Bassoon => 0.0035,
                    ReedKind::Contrabassoon => 0.0040,
                    _ => 0.06,
                };
                if self.x[48] > 0.0 {
                    self.q_rad * 1.45 + self.x[49] * mp_mix * p_mp
                } else {
                    (p_bell_in - p_bell) * 1.45 + mp_mix * p_mp
                }
            }
        };
        if spec.bore == BoreType::Cylindrical && spec.break_note > 0.0 {
            let beta_fb = 0.008 - 0.020 * r_low + 0.55 * r_th_bump + 0.26 * r_cl + 1.15 * r_alt;
            let beta_hi = 0.36 * (1.0 - 0.80 * r_cl);
            let asym_raw = self.asym_lp.process(p_mp * p_mp);
            rad_in += beta_fb * self.asym_dc.process(asym_raw)
                + beta_hi * self.asym_hp.process(asym_raw);
        }

        let pad_n = self.pad_bp.process(n_raw);
        let rod_n = self.rod_bp.process(n_raw);
        let key_click = (pad_n * 0.065 + rod_n * 0.035) * self.click_env * (1.0 + 5.0 * self.wl[3])
            + pad_n * 0.5 * self.trans * self.trans_depth * p.pad_noise;
        // mechanical noise does not follow the tone's level trim
        let key_click = key_click
            * (1.0 + (10f64.powf(-0.05 * self.x[34]) - 1.0) * ((p.key_click - 0.35) / 3.0).clamp(0.0, 1.0));
        let sax_expr_gain = if spec.bore == BoreType::Conical && spec.reed == ReedType::SingleReed {
            0.30 + 0.933 * e.powf(1.05)
        } else {
            1.0
        };
        let air_halo = if self.kind == ReedKind::BassClarinet {
            breath_n
                * (0.0012 * sub_tone * (0.35 + 0.65 * e) + 0.006 * fl_amt * fl_wave)
                * self.env
        } else if spec.bore == BoreType::Cylindrical {
            breath_n
                * (0.0045 * sub_tone * (0.35 + 0.65 * e) + 0.028 * fl_amt * fl_wave)
                * self.env
        } else if spec.reed == ReedType::SingleReed {
            breath_n
                * (0.014 * sub_tone * (1.0 - 0.55 * e) * sax_expr_gain + 0.026 * fl_amt * fl_wave)
                * self.env
        } else {
            breath_n * (0.0045 * fl_amt * fl_wave) * self.env
        };

        let rad_sig = if spec.bore == BoreType::Cylindrical {
            self.expr_lp.process(self.rad_hp_cl.process(rad_in) * 0.65)
        } else if spec.reed == ReedType::SingleReed {
            self.expr_lp
                .process(self.rad_hp.process(rad_in) * 0.65 * sax_expr_gain)
        } else {
            let (gb, gs, gp) = match self.kind {
                ReedKind::Oboe => (0.272, 1.050, 1.090),
                ReedKind::EnglishHorn => (0.281, 1.121, 1.033),
                ReedKind::Bassoon => (0.446, 0.630, 0.809),
                ReedKind::Contrabassoon => (0.448, 2.328, 1.132),
                _ => (0.30, 1.00, 1.05),
            };
            let dr_expr_gain = gb + gs * e.powf(gp);
            self.expr_lp
                .process(self.rad_hp_cl.process(rad_in) * 0.65 * dr_expr_gain)
        };
        let shaped = if spec.bore == BoreType::Cylindrical {
            self.f3_shelf.process(self.f2.process(self.f1.process(rad_sig)))
        } else {
            rad_sig
        };
        // turbulence at the reed gap (scales with breath and with how far the reed is open),
        // tongue-release burst, leak hiss and a loose-ligature buzz when the reed closes
        let gap = self.reed_h.clamp(0.0, 1.0);
        let turb = breath_n
            * (self.x[21] * 10f64.powf(0.05 * self.x[22] * (e - 0.75)) * p.breath_noise
                * (1.0 + 3.0 * fl_amt * fl_wave + 2.5 * gr_amt)
                * (0.4 + 0.6 * gap)
                * self.env
                + self.burst
                + 0.25 * self.w_leak_s * self.env)
            + rod_n * 0.05 * self.wl[3] * (1.0 - gap) * self.env;
        let mut out = shaped + key_click + air_halo + turb;
        if self.rad_on {
            for b in &mut self.rad {
                out = b.process(out);
            }
        }
        if self.x[46] > 0.0 {
            // tone-hole lattice cutoff: above it the open holes stop radiating coherently
            out = self.hole_lp.process(out);
        }
        out = self.rad_shelf.process(out) * self.lvl_gain;
        // upper modes of a long air column take a few round trips to fill
        let olp = self.on_lp.process(out);
        out += (self.x[44] * self.ov).min(1.0) * (olp - out);
        let mlp = self.mute_lp.process(out);
        out += p.bell_mute.clamp(0.0, 1.0) * (0.8 * mlp - out);

        self.energy = self.energy * 0.9994 + out.abs() * 0.0006;
        if self.releasing && self.env <= 0.0 && self.energy < 1e-5 {
            self.active = false;
        }
        out
    }
}

/// Real-time SYMP-ready Single-Reed & Double-Reed Woodwind MIDI synthesizer.
pub struct ReedSynth {
    voice: ReedVoice,
    pub params: ReedParams,
    pub pitch_bend_range: f64,
    held_notes: Vec<u8>,
    sustained_notes: Vec<u8>,
    sustain_down: bool,
    kind: ReedKind,
    ctl: [f64; NCTL],
    wear: Wear,
}

impl ReedSynth {
    pub fn new(kind: ReedKind, sample_rate: f64, seed: u64) -> Self {
        let mut s = Self {
            voice: ReedVoice::new(kind, sample_rate, seed),
            params: ReedParams::default(),
            pitch_bend_range: 2.0,
            held_notes: Vec::with_capacity(16),
            sustained_notes: Vec::with_capacity(16),
            sustain_down: false,
            kind,
            ctl: [0.0; NCTL],
            wear: Wear::default(),
        };
        for i in 0..NCTL {
            s.ctl[i] = DEFAULTS[i];
            s.apply(i);
        }
        s
    }

    pub fn set_micro_tuning(&mut self, preset: MicroTuningPreset) {
        self.params.micro_tuning_cents = preset.cents();
    }

    pub fn note_on(&mut self, note: u8, velocity: u8) {
        if velocity == 0 {
            self.note_off(note);
            return;
        }
        let vel = (velocity as f64 / 127.0).clamp(0.05, 1.0);
        let was_sounding = !self.held_notes.is_empty() || !self.sustained_notes.is_empty();
        self.sustained_notes.retain(|&n| n != note);
        self.held_notes.retain(|&n| n != note);
        self.held_notes.push(note);

        if was_sounding {
            // slurred: a soft landing velocity is a slower finger / lip glide
            let base = self.params.portamento_ms;
            self.params.portamento_ms = base + if vel < 0.35 { 8.0 + (0.35 - vel) * 110.0 } else { 0.0 };
            self.voice.glide_to(note as f64, &self.params);
            self.params.portamento_ms = base;
        } else {
            self.voice.note_on(note as f64, vel, &self.params);
        }
    }

    pub fn note_off(&mut self, note: u8) {
        self.held_notes.retain(|&n| n != note);
        if self.sustain_down {
            if !self.sustained_notes.contains(&note) {
                self.sustained_notes.push(note);
            }
            return;
        }
        if let Some(&last) = self.held_notes.last().or_else(|| self.sustained_notes.last()) {
            self.voice.glide_to(last as f64, &self.params);
        } else {
            self.voice.note_off();
        }
    }

    pub fn control_change(&mut self, cc: u8, value: u8) {
        let norm = (value as f64 / 127.0).clamp(0.0, 1.0);
        match cc {
            64 => {
                let down = value >= 64;
                if self.sustain_down && !down {
                    self.sustain_down = false;
                    self.sustained_notes.clear();
                    if self.held_notes.is_empty() {
                        self.voice.note_off();
                    }
                } else {
                    self.sustain_down = down;
                }
            }
            120 | 123 => self.panic(),
            _ => {
                if let Some(i) = table(self.kind).iter().position(|c| c.cc == Some(cc)) {
                    self.ctl[i] = norm;
                    self.apply(i);
                }
            }
        }
    }

    /// Normalized control -> physical parameter.
    fn apply(&mut self, i: usize) {
        let (v, p) = (self.ctl[i], &mut self.params);
        match i {
            0 => p.expression = v,
            1 => p.vibrato_depth = v * 24.0,
            2 => p.vibrato_rate = 3.0 + 5.0 * v,
            3 => p.vibrato_type = v,
            4 => p.portamento_ms = 2.0 + 300.0 * v * v,
            5 => p.flutter_tongue = v,
            6 => p.growl = v,
            7 => p.breath_noise = 4.0 * v * v,
            8 => p.sub_tone = 0.30 + 0.70 * v,
            9 => p.flutter_rate = 0.6 + 0.8 * v,
            10 => p.growl_freq = 45.0 + 115.0 * v,
            11 => p.embouchure = v,
            12 => p.reed_strength = v,
            13 => p.reed_position = v,
            14 => p.throat = v,
            15 => p.tongue = v,
            16 => p.overblow = v,
            17 => p.multiphonic = v,
            18 => p.alt_fingering = v,
            19 => p.half_hole = v,
            20 => p.slap = v,
            21 => p.formant_shift = v,
            22 => p.bore_scale = v,
            23 => p.key_click = 0.35 * (v / 0.35).powf(3.2),
            24 => p.pad_noise = v,
            25 => p.bell_mute = v,
            26 => p.staccato = v,
            27 => p.compression = v,
            28 => p.volume = 0.05 + 1.15 * v,
            29 => p.ambience = v,
            30 => p.room_size = 0.35 + 1.15 * v,
            31 => p.distance = v,
            32 => p.angle = 2.0 * v - 1.0,
            _ => p.mic_spread = 2.0 * v,
        }
    }

    pub fn pitch_bend(&mut self, value_14bit: u16) {
        let centered = ((value_14bit.min(16383) as f64) - 8192.0) / 8192.0;
        self.params.pitch_bend = centered * self.pitch_bend_range;
    }

    pub fn panic(&mut self) {
        self.held_notes.clear();
        self.sustained_notes.clear();
        self.sustain_down = false;
        self.voice.note_off();
    }

    pub fn render_stereo(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let len = out_l.len().min(out_r.len());
        for i in 0..len {
            let (l, r) = self.voice.process_stereo(&self.params);
            out_l[i] += l;
            out_r[i] += r;
        }
    }
}

#[inline]
fn smoothstep(x: f64) -> f64 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn soft_limit(x: f32) -> f32 {
    let ax = x.abs();
    if ax <= 0.85 {
        x
    } else {
        x.signum() * (0.85 + 0.14 * ((ax - 0.85) / 0.14).tanh())
    }
}

// ---------------------------------------------------------------------------
// Suite interface
// ---------------------------------------------------------------------------

const NCTL: usize = 34;

macro_rules! controls {
    ($fl:expr, $gr:expr, $br:expr, $su:expr) => {
        &[
            ControlSpec::new("expression", "Breath pressure", ControlGroup::Performance, Some(11)),
            ControlSpec::new("vibrato_depth", "Vibrato depth", ControlGroup::Performance, Some(1)),
            ControlSpec::new("vibrato_rate", "Vibrato rate", ControlGroup::Performance, Some(76)),
            ControlSpec::new("vibrato_type", "Vibrato: diaphragm .. jaw", ControlGroup::Performance, Some(77)),
            ControlSpec::new("portamento", "Legato / portamento time", ControlGroup::Performance, Some(5)),
            ControlSpec::new("flutter", "Flutter tongue", ControlGroup::Excitation, Some($fl)),
            ControlSpec::new("growl", "Growl", ControlGroup::Excitation, Some($gr)),
            ControlSpec::new("breath_noise", "Breath noise", ControlGroup::Excitation, Some($br)),
            ControlSpec::new("subtone", "Subtone", ControlGroup::Excitation, Some($su)),
            ControlSpec::new("flutter_rate", "Flutter rate", ControlGroup::Excitation, Some(12)),
            ControlSpec::new("growl_rate", "Growl pitch", ControlGroup::Excitation, Some(13)),
            ControlSpec::bipolar("embouchure", "Embouchure (lip pressure)", ControlGroup::Excitation, Some(14)),
            ControlSpec::bipolar("reed_strength", "Reed strength", ControlGroup::Excitation, Some(15)),
            ControlSpec::bipolar("reed_position", "Reed position in mouth", ControlGroup::Excitation, Some(16)),
            ControlSpec::bipolar("throat", "Throat resonance", ControlGroup::Excitation, Some(17)),
            ControlSpec::bipolar("tongue", "Tongue hardness", ControlGroup::Excitation, Some(18)),
            ControlSpec::new("overblow", "Overblow / register vent", ControlGroup::Resonator, Some(19)),
            ControlSpec::new("multiphonic", "Multiphonic", ControlGroup::Resonator, Some(31)),
            ControlSpec::new("alt_fingering", "Alternate fingering", ControlGroup::Resonator, Some(70)),
            ControlSpec::new("half_hole", "Half-hole", ControlGroup::Resonator, Some(71)),
            ControlSpec::new("slap_tongue", "Slap tongue", ControlGroup::Excitation, Some(72)),
            ControlSpec::bipolar("formant_shift", "Formant shift", ControlGroup::Resonator, Some(73)),
            ControlSpec::bipolar("bore_scale", "Bore / mouthpiece scale", ControlGroup::Resonator, Some(75)),
            ControlSpec::new("key_noise", "Key noise", ControlGroup::Mechanics, Some(78)),
            ControlSpec::new("pad_noise", "Pad noise / finger transitions", ControlGroup::Mechanics, Some(79)),
            ControlSpec::new("bell_mute", "Bell mute", ControlGroup::Resonator, Some(80)),
            ControlSpec::new("staccato", "Staccato", ControlGroup::Performance, Some(81)),
            ControlSpec::new("compression", "Compression", ControlGroup::Space, Some(82)),
            ControlSpec::new("volume", "Volume", ControlGroup::Space, Some(7)),
            ControlSpec::new("room", "Room amount", ControlGroup::Space, Some(91)),
            ControlSpec::new("room_size", "Room size", ControlGroup::Space, Some(92)),
            ControlSpec::new("distance", "Mic distance", ControlGroup::Space, Some(93)),
            ControlSpec::bipolar("angle", "Player angle", ControlGroup::Space, Some(10)),
            ControlSpec::bipolar("mic_spread", "Mic spread", ControlGroup::Space, Some(94)),
        ]
    };
}

/// Saxophones and double reeds follow the measured SWAM map (20 flutter, 21 growl,
/// 22 breath, 23 subtone).
pub static CONTROLS: &[ControlSpec] = controls!(20, 21, 22, 23);
/// SWAM clarinets leave CC 20-30 unassigned, so the same controls sit on 85-88.
pub static CONTROLS_CLARINET: &[ControlSpec] = controls!(85, 86, 87, 88);

const DEFAULTS: [f64; NCTL] = [
    0.72, 0.0, 0.44, 1.0, 0.1633, 0.0, 0.0, 0.5, 0.0, 0.5, 0.339, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.5, 0.5, 0.35, 0.35, 0.0, 0.0, 0.35, 0.826, 0.55, 0.739, 0.35, 0.5, 0.5,
];

fn table(kind: ReedKind) -> &'static [ControlSpec] {
    if kind.spec().bore == BoreType::Cylindrical {
        CONTROLS_CLARINET
    } else {
        CONTROLS
    }
}

impl PmsInstrument for ReedSynth {
    fn note_on(&mut self, note: u8, velocity: u8) {
        ReedSynth::note_on(self, note, velocity);
    }
    fn note_off(&mut self, note: u8) {
        ReedSynth::note_off(self, note);
    }
    fn note_off_velocity(&mut self, note: u8, velocity: u8) {
        // fast release = tongue stops the reed; slow = the breath is let go
        self.voice.rel_scale = 2f64.powf((velocity as f64 - 64.0) / 40.0);
        ReedSynth::note_off(self, note);
    }
    fn control_change(&mut self, cc: u8, value: u8) {
        ReedSynth::control_change(self, cc, value);
    }
    fn pitch_bend(&mut self, value_14bit: u16) {
        ReedSynth::pitch_bend(self, value_14bit);
    }
    fn set_bend_range(&mut self, semitones: f64) {
        let c = self.params.pitch_bend / self.pitch_bend_range.max(1e-9);
        self.pitch_bend_range = semitones;
        self.params.pitch_bend = c * semitones;
    }
    fn channel_pressure(&mut self, v: f64) {
        self.params.pressure = v.clamp(0.0, 1.0);
    }
    fn poly_pressure(&mut self, note: u8, v: f64) {
        if self.held_notes.last() == Some(&note) {
            self.params.pressure = v.clamp(0.0, 1.0);
        }
    }
    fn note_bend(&mut self, note: u8, semitones: f64) {
        if self.held_notes.last().map_or(true, |&n| n == note) {
            self.params.note_bend = semitones;
        }
    }
    fn note_timbre(&mut self, note: u8, v: f64) {
        if self.held_notes.last().map_or(true, |&n| n == note) {
            self.params.timbre = v.clamp(0.0, 1.0);
        }
    }
    fn controls(&self) -> &'static [ControlSpec] {
        table(self.kind)
    }
    fn set_control(&mut self, id: &str, norm: f64) -> bool {
        if let Some(i) = CONTROLS.iter().position(|c| c.id == id) {
            self.ctl[i] = norm.clamp(0.0, 1.0);
            self.apply(i);
            return true;
        }
        // fitting hook: raw voicing vector, not part of the public table
        if let Some(i) = id.strip_prefix("_x").and_then(|n| n.parse::<usize>().ok()) {
            self.voice.set_x(i, norm);
            return true;
        }
        false
    }
    fn get_control(&self, id: &str) -> Option<f64> {
        CONTROLS.iter().position(|c| c.id == id).map(|i| self.ctl[i])
    }
    fn set_wear(&mut self, wear: Wear) {
        self.wear = wear;
        self.voice.set_wear(wear);
    }
    fn wear(&self) -> Wear {
        self.wear
    }
    fn set_tuning_hz(&mut self, a4: f64) {
        self.params.tuning_hz = a4;
    }
    fn set_micro_tuning(&mut self, cents: [f64; 12]) {
        self.params.micro_tuning_cents = cents;
    }
    fn panic(&mut self) {
        ReedSynth::panic(self);
    }
    fn render(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        out_l.fill(0.0);
        out_r.fill(0.0);
        self.render_stereo(out_l, out_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::suite::CATALOG;

    const FS: f64 = 48_000.0;
    const KINDS: [ReedKind; 11] = [
        ReedKind::BbClarinet,
        ReedKind::EbClarinet,
        ReedKind::BassClarinet,
        ReedKind::SopranoSax,
        ReedKind::AltoSax,
        ReedKind::TenorSax,
        ReedKind::BaritoneSax,
        ReedKind::Oboe,
        ReedKind::EnglishHorn,
        ReedKind::Bassoon,
        ReedKind::Contrabassoon,
    ];

    fn play(s: &mut ReedSynth, n: usize) -> Vec<f32> {
        let (mut l, mut r) = (vec![0f32; n], vec![0f32; n]);
        for (a, b) in l.chunks_mut(64).zip(r.chunks_mut(64)) {
            PmsInstrument::render(s, a, b);
        }
        l.iter().zip(&r).map(|(a, b)| 0.5 * (a + b)).collect()
    }

    /// Pitch error in cents from the autocorrelation peak near the expected period.
    fn cents(x: &[f32], f: f64) -> f64 {
        let t = FS / f;
        let n = x.len() - (2.2 * t) as usize - 2;
        let ac = |lag: usize| (0..n).map(|i| x[i] as f64 * x[i + lag] as f64).sum::<f64>();
        // two periods: twice the resolution, and an octave error fails outright
        let (lo, hi) = ((1.88 * t) as usize, (2.12 * t) as usize + 1);
        let v: Vec<f64> = (lo..=hi).map(ac).collect();
        let k = (1..v.len() - 1).max_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap()).unwrap();
        let d = 0.5 * (v[k - 1] - v[k + 1]) / (v[k - 1] - 2.0 * v[k] + v[k + 1]);
        1200.0 * (2.0 * t / ((lo + k) as f64 + d)).log2()
    }

    #[test]
    fn every_note_speaks_in_tune_at_every_dynamic() {
        let mut bad = Vec::new();
        for kind in KINDS {
            let def = CATALOG.iter().find(|d| d.id == kind.name()).unwrap();
            for note in def.range.0..=def.range.1 {
                for (dynamic, cc, vel) in [("pp", 30u8, 35u8), ("mf", 90, 85), ("ff", 127, 122)] {
                    let mut s = ReedSynth::new(kind, FS, 7);
                    s.control_change(11, cc);
                    s.note_on(note, vel);
                    let x = play(&mut s, 40_000);
                    let tail = &x[19_000..];
                    let rms = (tail.iter().map(|v| (v * v) as f64).sum::<f64>() / tail.len() as f64).sqrt();
                    let pk = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let c = cents(tail, midi_to_hz(note as f64));
                    if !x.iter().all(|v| v.is_finite()) || rms < 2e-4 || pk > 0.98 || c.abs() >= 5.0 {
                        bad.push(format!("{} {note} {dynamic}: rms {rms:.5} pk {pk:.2} {c:+.1}c", kind.name()));
                    }
                }
            }
        }
        assert!(bad.is_empty(), "{} failures:\n{}", bad.len(), bad.join("\n"));
    }

    #[test]
    fn controls_are_complete_and_default_is_a_no_op() {
        for kind in [ReedKind::BbClarinet, ReedKind::TenorSax, ReedKind::Bassoon] {
            let mut a = ReedSynth::new(kind, FS, 3);
            let mut b = ReedSynth::new(kind, FS, 3);
            let t = PmsInstrument::controls(&a);
            assert_eq!(t.len(), NCTL);
            for (i, c) in t.iter().enumerate() {
                assert!(t[..i].iter().all(|o| o.id != c.id && o.cc != c.cc), "duplicate {}", c.id);
                assert!(!matches!(c.cc, Some(102..=112) | Some(20..=30) if kind == ReedKind::BbClarinet));
                let v = b.get_control(c.id).unwrap();
                assert!(b.set_control(c.id, v));
            }
            assert!(!a.set_control("nope", 0.5));
            a.note_on(60, 100);
            b.note_on(60, 100);
            assert_eq!(play(&mut a, 9_000), play(&mut b, 9_000));
            // every control moves the sound somewhere in its range, without NaN
            for c in t.iter().filter(|c| !["vibrato_rate", "vibrato_type", "flutter_rate", "growl_rate"].contains(&c.id)) {
                let run = |v: f64| {
                    let mut s = ReedSynth::new(kind, FS, 3);
                    s.set_control(c.id, v);
                    s.note_on(60, 100);
                    let mut x = play(&mut s, 12_000);
                    s.note_on(62, 90);
                    s.note_off(60);
                    x.extend(play(&mut s, 12_000));
                    x
                };
                let (lo, hi) = (run(0.0), run(1.0));
                assert!(lo.iter().chain(&hi).all(|v| v.is_finite()), "{}", c.id);
                assert!(lo != hi, "{} is inert on {}", c.id, kind.name());
            }
        }
    }

    #[test]
    fn measured_cc_map() {
        let cc = |k: ReedKind, id: &str| table(k).iter().find(|c| c.id == id).unwrap().cc;
        for k in [ReedKind::AltoSax, ReedKind::Oboe] {
            assert_eq!((cc(k, "flutter"), cc(k, "growl"), cc(k, "breath_noise"), cc(k, "subtone")), (Some(20), Some(21), Some(22), Some(23)));
        }
        // SWAM clarinets: nothing on 20..30
        let mut a = ReedSynth::new(ReedKind::BbClarinet, FS, 3);
        let mut b = ReedSynth::new(ReedKind::BbClarinet, FS, 3);
        for n in 20..=30 {
            b.control_change(n, 127);
        }
        a.note_on(60, 100);
        b.note_on(60, 100);
        assert_eq!(play(&mut a, 6_000), play(&mut b, 6_000));
    }

    #[test]
    fn wear_is_identity_at_zero_deterministic_and_playable() {
        for kind in [ReedKind::BbClarinet, ReedKind::AltoSax, ReedKind::Contrabassoon] {
            let note = (kind.spec().note_min + 5.0) as u8;
            let render = |w: Option<Wear>| {
                let mut s = ReedSynth::new(kind, FS, 11);
                if let Some(w) = w {
                    PmsInstrument::set_wear(&mut s, w);
                }
                s.note_on(note, 100);
                let mut x = play(&mut s, 30_000);
                s.note_on(note + 4, 90);
                s.note_off(note);
                x.extend(play(&mut s, 10_000));
                x
            };
            let mint = render(None);
            assert_eq!(mint, render(Some(Wear::new(0.0, 9))), "wear 0 must be bit-identical");
            let (w1, w2) = (render(Some(Wear::new(0.6, 5))), render(Some(Wear::new(0.6, 5))));
            assert_eq!(w1, w2);
            assert!(w1 != mint && w1 != render(Some(Wear::new(0.6, 6))));
            let wreck = render(Some(Wear::new(1.0, 5)));
            let rms = (wreck[15_000..30_000].iter().map(|v| (v * v) as f64).sum::<f64>() / 15_000.0).sqrt();
            assert!(wreck.iter().all(|v| v.is_finite()) && rms > 2e-4, "{} wreck rms {rms}", kind.name());
        }
    }

    #[test]
    fn expressive_inputs_are_finite_and_bounded() {
        for kind in KINDS {
            let mut s = ReedSynth::new(kind, FS, 5);
            let n = (kind.spec().note_min + 12.0) as u8;
            s.note_on(n, 110);
            let mut x = play(&mut s, 6_000);
            PmsInstrument::channel_pressure(&mut s, 1.0);
            PmsInstrument::note_bend(&mut s, n, 1.5);
            PmsInstrument::note_timbre(&mut s, n, 1.0);
            s.pitch_bend(16_383);
            for c in [1u8, 19, 31, 71, 72, 80] {
                s.control_change(c, 127);
            }
            x.extend(play(&mut s, 12_000));
            s.note_on(n + 7, 60);
            PmsInstrument::note_off_velocity(&mut s, n, 120);
            x.extend(play(&mut s, 12_000));
            PmsInstrument::note_off_velocity(&mut s, n + 7, 10);
            x.extend(play(&mut s, 30_000));
            assert!(x.iter().all(|v| v.is_finite() && v.abs() <= 1.0), "{}", kind.name());
            let tail = x[x.len() - 2_000..].iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(tail < 0.02, "{} does not stop: {tail}", kind.name());
        }
    }
}
