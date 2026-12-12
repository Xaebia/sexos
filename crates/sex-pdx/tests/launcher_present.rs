// SPDX-License-Identifier: GPL-3.0-only
//! The launcher shows only programs this machine has (`spotlight::set_absent`,
//! `config::PRESENT`): an edition without an app shows no tile for it.
use sex_pdx::spotlight::*;

#[test]
fn absent_programs_leave_the_launcher() {
    let (all, n_all) = filter_catalog_without(Category::All, "", 0);
    assert_eq!(n_all, CATALOG_LEN);
    let gone = CATALOG.iter().position(|a| a.target == LaunchTarget::Program("flash")).unwrap();
    let (order, n) = filter_catalog_without(Category::All, "", 1 << gone);
    assert_eq!(n, CATALOG_LEN - 1);
    assert!(!order[..n].contains(&gone));
    // The rest keeps its order, so tiles do not shuffle when one goes.
    let rest: Vec<usize> = all[..n_all].iter().copied().filter(|i| *i != gone).collect();
    assert_eq!(&order[..n], &rest[..]);
    // Typing its name finds nothing to start either.
    let (order, n) = filter_catalog_without(Category::All, "flash", 1 << gone);
    assert!(!order[..n].contains(&gone));
}

#[test]
fn only_tiles_that_need_a_program_can_be_absent() {
    let possible = absent_possible();
    for (i, app) in CATALOG.iter().enumerate() {
        let needs = matches!(app.target, LaunchTarget::Program(_));
        assert_eq!(possible >> i & 1 == 1, needs, "{}", app.id);
        assert_eq!(needed_program(i).is_some(), needs);
    }
    assert_eq!(needed_program(CATALOG_LEN), None);
    // Files, Settings, the terminal and commands have a built-in fallback: a mask
    // naming only those changes nothing.
    assert!(!set_absent(!possible));
    assert_eq!(absent(), 0);
    assert!(CATALOG_LEN <= 2 * PRESENT_CHUNK);
}
