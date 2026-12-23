// SPDX-License-Identifier: MIT
//! Only the Shell may say which program is in front.
use sex_pdx::nvidia_gpu::{front_program, FRONT_OP, SHELL_PD};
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
