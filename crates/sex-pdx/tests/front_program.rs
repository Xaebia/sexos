// SPDX-License-Identifier: MIT
//! Only the Shell may say which program is in front.
use sex_pdx::nvidia_gpu::{front_program, FRONT_OP, SHELL_FRONT_SLOT, SHELL_PD};
use sex_pdx::shell_ready::SHELL_PD_ID;

#[test]
fn the_shell_names_the_front_program_or_none() {
    assert_eq!(SHELL_PD, SHELL_PD_ID);
    assert_eq!(front_program(FRONT_OP, [41, 0, 0], SHELL_PD_ID), Some(41));
    assert_eq!(front_program(FRONT_OP, [0, 0, 0], SHELL_PD_ID), Some(0));
}

#[test]
fn a_program_cannot_put_itself_in_front() {
    assert_eq!(front_program(FRONT_OP, [41, 0, 0], 41), None);
    assert_eq!(front_program(FRONT_OP, [41, 0, 0], 0), None);
}

#[test]
fn malformed_messages_name_nobody() {
    assert_eq!(front_program(FRONT_OP, [41, 1, 0], SHELL_PD_ID), None);
    assert_eq!(front_program(FRONT_OP, [41, 0, 1], SHELL_PD_ID), None);
    assert_eq!(front_program(FRONT_OP, [1 << 32, 0, 0], SHELL_PD_ID), None);
    assert_eq!(front_program(FRONT_OP + 1, [41, 0, 0], SHELL_PD_ID), None);
}

/// The Shell first shared a program's GPU slot, 265, which in the Shell's own table is a
/// program row's close route: the kernel stopped at boot on the NVIDIA entry (x17 v624).
#[test]
fn the_shells_gpu_route_shares_no_slot_with_its_other_routes() {
    use sex_pdx::{app_catalog::INCARNATIONS, program_pool};
    assert!(SHELL_FRONT_SLOT as usize >= program_pool::BASE + 4 * program_pool::ROWS);
    for i in INCARNATIONS.iter() {
        let mut slots = [Some(i.lifecycle_slot as u64), Some(i.close_slot), i.activation_slot.map(|s| s as u64),
            Some(i.route_slot as u64), Some(i.surface), i.shell_surface];
        assert!(slots.iter_mut().all(|slot| slot.take() != Some(SHELL_FRONT_SLOT)), "target {}", i.target);
    }
}
