#![allow(semicolon_in_expressions_from_macros)] // SexOS: a path crate gets no --cap-lints; upstream is built from crates.io
yazi_macro::mod_pub!(input);

yazi_macro::mod_flat!(clear clipboard scrollable step);

pub fn init() { CLIPBOARD.with(<_>::default); }
