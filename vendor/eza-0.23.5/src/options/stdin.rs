// SPDX-FileCopyrightText: 2024 Christina Sørensen
// SPDX-License-Identifier: EUPL-1.2
//
// SPDX-FileCopyrightText: 2023-2024 Christina Sørensen, eza contributors
// SPDX-FileCopyrightText: 2014 Benjamin Sago
// SPDX-License-Identifier: MIT
use clap::ArgMatches;

use crate::options::Vars;
use crate::options::vars::EZA_STDIN_SEPARATOR;
use std::ffi::OsString;
#[cfg(not(target_os = "hermit"))]
use std::io;
#[cfg(not(target_os = "hermit"))]
use std::io::IsTerminal;

// SexOS: std's Hermit `is_terminal` is always false (hermit-abi), which made a plain
// `eza` wait for file names on the console. sex-std's `sys_isatty` knows the console.
#[cfg(target_os = "hermit")]
fn stdin_is_terminal() -> bool {
    unsafe extern "C" {
        fn sys_isatty(fd: i32) -> i32;
    }
    unsafe { sys_isatty(0) != 0 }
}
#[cfg(not(target_os = "hermit"))]
fn stdin_is_terminal() -> bool {
    io::stdin().is_terminal()
}

#[derive(Debug, PartialEq)]
pub enum FilesInput {
    Stdin(OsString),
    Args,
}

impl FilesInput {
    pub fn deduce<V: Vars>(matches: &ArgMatches, vars: &V) -> Self {
        if matches.get_flag("stdin") || !stdin_is_terminal() {
            let separator = vars
                .get(EZA_STDIN_SEPARATOR)
                .unwrap_or(OsString::from("\n"));
            FilesInput::Stdin(separator)
        } else {
            FilesInput::Args
        }
    }
}
