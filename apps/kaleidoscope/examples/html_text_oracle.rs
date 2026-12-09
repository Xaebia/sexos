// SPDX-License-Identifier: GPL-3.0-only
//! Host oracle for `scripts/https_html_gate.py`: reads HTML from stdin, converts it
//! via `kaleidoscope::html_text::convert`, writes link/truncation stats to stderr and
//! converted UTF-8 text to stdout.
use std::io::{Read, Write};

fn main() {
    let mut input = Vec::new();
    std::io::stdin().read_to_end(&mut input).unwrap();
    let mut out = vec![0u8; 12288];
    let c = kaleidoscope::html_text::convert(&input, &mut out);
    eprintln!("{} {}", c.links, c.truncated as u8);
    std::io::stdout().write_all(&out[..c.len]).unwrap();
}
