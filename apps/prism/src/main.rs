// SPDX-License-Identifier: GPL-3.0-only
//! Prism: Kaleidoscope's WebKit view. The window, the keys and pointer, the fonts and
//! (next) the network are Rust on SexOS's own stack; the page engine is WebKit's C++
//! (ports/webkit), reached through its small C face.
//!
//!   run +net prism [ADDRESS]        (+net gives the program the network)
//!
//! With no address it shows its own start page; `about:check` is a page that answers
//! typed keys in its title. What it tells the system log:
//!
//!   [prism.ready] target=T task=K fonts=N size=WxH
//!   [prism.title] TITLE                           (the first 50 titles pages set)
//!   [prism.loaded] title="..." url=... requests=N failed=F   (each page that finished loading)
//!   [prism.frame] n=N ink=PIXELS ms=MS            (the first frames, and then every 300th)
//!   [prism.failed] code=C url=... message=...
use sex_libc as _;
use sex_std as _;

mod keys;

// Room for scripts/key_bytes_fix.py: a call whose distance holds bytes the loader refuses
// is sent by way of a jump written here. Kept by the linker ("R") though nothing names it.
core::arch::global_asm!(
    ".pushsection .text.sexos_key_stubs,\"axR\",@progbits",
    ".globl sexos_key_stubs", "sexos_key_stubs:", ".fill 1024, 1, 0xcc",
    ".globl sexos_key_stubs_end", "sexos_key_stubs_end:", ".popsection",
);

#[cfg(webkit)]
mod engine;
#[cfg(webkit)]
mod desk;
#[cfg(webkit)]
mod keep;
#[cfg(webkit)]
mod cache;
mod net;
#[cfg(webkit)]
mod view;

#[cfg(webkit)]
fn main() {
    view::run(std::env::args().nth(1));
    std::process::exit(0);
}

#[cfg(not(webkit))]
fn main() {
    println!("Prism was built without its WebKit engine.\nBuild the engine with ports/webkit/build_webcore.sh, then build Prism with SEXOS_WEBKIT_BUILD set (scripts/build_prism.sh does both).");
}
