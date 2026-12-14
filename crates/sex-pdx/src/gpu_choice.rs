// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
//! Hybrid graphics: which GPU a program runs on. The integrated GPU runs the system; the
//! discrete one is powered only for a program that asks for it, and may be given to it
//! whole. Pure rules, no calls: the launcher, Settings and the GPU services share them.
//!
//! Who decides, strongest first: a launch flag (`--gpu=rtx|intel|auto`), the person's
//! per-app choice in Settings, the app's catalog default (`gpu = "rtx"` or
//! `"rtx-exclusive"`). `Auto` at a stronger level hands the choice to the next one.

/// The person's or the launch flag's choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pref { Auto, PowerSaving, HighPerformance }

/// What an app's catalog entry asks for by default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppDefault { Integrated, Discrete, DiscreteExclusive }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gpu { Integrated, Discrete }

/// Machine state at launch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Facts {
    /// A discrete GPU with a driver exists in this boot.
    pub discrete: bool,
    pub on_battery: bool,
    /// Another program holds the discrete GPU exclusively.
    pub taken: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Choice {
    pub gpu: Gpu,
    /// The program's hold keeps others off the discrete GPU while it runs.
    pub exclusive: bool,
    /// Why, for the launch log and the app's Info sheet.
    pub why: Why,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why { Flag, Setting, AppDefault, Battery, NoDiscrete, Taken, System }

/// The choice for one launch.
pub fn choose(app: AppDefault, setting: Pref, flag: Pref, f: Facts) -> Choice {
    let integrated = |why| Choice { gpu: Gpu::Integrated, exclusive: false, why };
    let (wants, why) = match (flag, setting) {
        (Pref::HighPerformance, _) => (true, Why::Flag),
        (Pref::PowerSaving, _) => (false, Why::Flag),
        (Pref::Auto, Pref::HighPerformance) => (true, Why::Setting),
        (Pref::Auto, Pref::PowerSaving) => (false, Why::Setting),
        (Pref::Auto, Pref::Auto) => match app {
            AppDefault::Integrated => (false, Why::System),
            // Left to the system, battery wins: the app's default waits for the charger.
            _ if f.on_battery => return integrated(Why::Battery),
            _ => (true, Why::AppDefault),
        },
    };
    if !wants { return integrated(why); }
    if !f.discrete { return integrated(Why::NoDiscrete); }
    if f.taken { return integrated(Why::Taken); }
    Choice { gpu: Gpu::Discrete, exclusive: app == AppDefault::DiscreteExclusive, why }
}

/// `--gpu=` value or Settings word: `rtx`/`discrete`/`high`, `intel`/`integrated`/`low`, `auto`.
pub fn parse_pref(word: &str) -> Option<Pref> {
    match word {
        "auto" => Some(Pref::Auto),
        "rtx" | "discrete" | "high" => Some(Pref::HighPerformance),
        "intel" | "integrated" | "low" => Some(Pref::PowerSaving),
        _ => None,
    }
}

/// A catalog entry's `gpu` field; absent or unknown means the integrated GPU.
pub fn parse_app_default(word: Option<&str>) -> AppDefault {
    match word {
        Some("rtx") | Some("discrete") => AppDefault::Discrete,
        Some("rtx-exclusive") | Some("discrete-exclusive") => AppDefault::DiscreteExclusive,
        _ => AppDefault::Integrated,
    }
}

/// The launch flag among a program's arguments (`--gpu=rtx`); `Auto` when absent.
pub fn flag_in<'a>(args: impl IntoIterator<Item = &'a str>) -> Pref {
    args.into_iter().filter_map(|a| a.strip_prefix("--gpu=")).find_map(parse_pref).unwrap_or(Pref::Auto)
}
