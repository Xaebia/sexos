use sex_pdx::gpu_choice::*;

const MAINS: Facts = Facts { discrete: true, on_battery: false, taken: false };

#[test]
fn ordinary_apps_stay_on_the_integrated_gpu() {
    let c = choose(AppDefault::Integrated, Pref::Auto, Pref::Auto, MAINS);
    assert_eq!((c.gpu, c.why), (Gpu::Integrated, Why::System));
}

#[test]
fn games_and_ai_get_the_discrete_gpu_whole_on_mains() {
    let c = choose(AppDefault::DiscreteExclusive, Pref::Auto, Pref::Auto, MAINS);
    assert_eq!(c, Choice { gpu: Gpu::Discrete, exclusive: true, why: Why::AppDefault });
    assert!(!choose(AppDefault::Discrete, Pref::Auto, Pref::Auto, MAINS).exclusive);
}

#[test]
fn on_battery_automatic_waits_but_an_explicit_choice_does_not() {
    let bat = Facts { on_battery: true, ..MAINS };
    assert_eq!(choose(AppDefault::DiscreteExclusive, Pref::Auto, Pref::Auto, bat).why, Why::Battery);
    let c = choose(AppDefault::Integrated, Pref::HighPerformance, Pref::Auto, bat);
    assert_eq!((c.gpu, c.why), (Gpu::Discrete, Why::Setting));
}

#[test]
fn the_flag_beats_the_setting_beats_the_app() {
    assert_eq!(choose(AppDefault::DiscreteExclusive, Pref::HighPerformance, Pref::PowerSaving, MAINS).why, Why::Flag);
    assert_eq!(choose(AppDefault::DiscreteExclusive, Pref::PowerSaving, Pref::Auto, MAINS).gpu, Gpu::Integrated);
    assert_eq!(choose(AppDefault::Integrated, Pref::PowerSaving, Pref::HighPerformance, MAINS).gpu, Gpu::Discrete);
}

#[test]
fn no_discrete_gpu_or_one_taken_falls_back() {
    assert_eq!(choose(AppDefault::Discrete, Pref::Auto, Pref::Auto, Facts { discrete: false, ..MAINS }).why, Why::NoDiscrete);
    assert_eq!(choose(AppDefault::Discrete, Pref::Auto, Pref::HighPerformance, Facts { taken: true, ..MAINS }).why, Why::Taken);
}

#[test]
fn words_parse() {
    assert_eq!(flag_in(["game", "--fullscreen", "--gpu=rtx"]), Pref::HighPerformance);
    assert_eq!(flag_in(["--gpu=bogus", "--gpu=intel"]), Pref::PowerSaving);
    assert_eq!(flag_in(["game"]), Pref::Auto);
    assert_eq!(parse_app_default(Some("rtx-exclusive")), AppDefault::DiscreteExclusive);
    assert_eq!(parse_app_default(None), AppDefault::Integrated);
    assert_eq!(parse_pref("discrete"), Some(Pref::HighPerformance));
}
