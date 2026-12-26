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
#[cfg(webkit)]
mod net;
// Stream Tube's streaming player and its pipeline, as they are in its source: one
// implementation of fetching ahead and pacing pictures for both programs.
#[cfg(webkit)]
extern crate alloc;
#[cfg(webkit)]
#[path = "../../streamtube/src/pipeline.rs"]
mod pipeline;
#[cfg(webkit)]
#[path = "../../streamtube/src/redirect.rs"]
mod redirect;
// The player reads live playlists through this name; the reader itself is sex-youtube's.
#[cfg(webkit)]
mod native { pub use sex_youtube::hls_media; }
#[cfg(webkit)]
#[allow(dead_code)]
#[path = "../../streamtube/src/player.rs"]
mod player;
#[cfg(webkit)]
mod media;
#[cfg(webkit)]
mod view;

#[cfg(webkit)]
fn main() {
    // C and C++ parts of the engine set themselves up in constructors (pixman picks its
    // drawing routines in one); a Rust program runs them itself, before any engine call.
    // The engine's clock, set before anything reads it. Left unset, the media code sets
    // one of its own on the first stream (no date, another start for the steady clock),
    // and every timer the engine had set stops with it.
    fn clock() -> (i64, u64) {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let steady = START.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64;
        let date = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as i64);
        (date, steady)
    }
    clock();
    sex_libc::time::set_clock(clock);
    unsafe { sex_libc::cxx::run_constructors() };
    view::run(std::env::args().nth(1));
    std::process::exit(0);
}

#[cfg(not(webkit))]
fn main() {
    println!("Prism was built without its WebKit engine.\nBuild the engine with ports/webkit/build_webcore.sh, then build Prism with SEXOS_WEBKIT_BUILD set (scripts/build_prism.sh does both).");
}
