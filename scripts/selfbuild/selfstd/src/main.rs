// SPDX-License-Identifier: GPL-3.0-only
//! Built on SexOS by native cargo, rustc and wild, then run there
//! (scripts/selfbuild/cargo_program_gate.py reads the line it prints).
//! This one names sex-std and calls it directly.

fn main() {
    let (program, _) = sex_std::identity();
    let (columns, rows) = sex_std::terminal::size();
    sex_std::record("selfstd: recorded through sex-std");
    println!(
        "selfstd: runtime=named identity={} args={} terminal={}x{}",
        program != 0,
        std::env::args().count(),
        columns,
        rows
    );
}
