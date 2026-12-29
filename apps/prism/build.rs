// SPDX-License-Identifier: GPL-3.0-only
//! Links the WebKit engine (ports/webkit) into Prism. `SEXOS_WEBKIT_BUILD` names WebKit's
//! build folder (the one ports/webkit/build_webcore.sh made: lib/libsexosengine.a, the whole
//! engine in one archive); `SEXOS_SYSROOT` the sysroot its libraries came from (default target/sexos-sysroot).
//! Without the engine the program still builds and says so: `cfg(webkit)` marks a build
//! that has it.
use std::{env, path::PathBuf};

fn main() {
    // The loader refuses code holding WRPKRU/XRSTOR bytes; a displacement can hold them
    // by chance. The build script links again with SEX_LAYOUT_SEED, which moves sections.
    println!("cargo:rerun-if-env-changed=SEX_LAYOUT_SEED");
    if let Some(seed) = env::var("SEX_LAYOUT_SEED").ok().filter(|s| !s.is_empty() && s != "0") {
        println!("cargo:rustc-link-arg-bins=--shuffle-sections=.rodata*={seed}");
        println!("cargo:rustc-link-arg-bins=--shuffle-sections=.text*={seed}");
    }
    // Layout and script recursion run deep: 16 MiB for the one thread that owns the engine.
    println!("cargo:rustc-link-arg-bins=-zstack-size=16777216");
    println!("cargo:rerun-if-env-changed=SEXOS_WEBKIT_BUILD");
    println!("cargo:rerun-if-env-changed=SEXOS_SYSROOT");
    println!("cargo::rustc-check-cfg=cfg(webkit)");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("hermit") { return; }
    let Some(webkit) = env::var("SEXOS_WEBKIT_BUILD").ok().filter(|s| !s.is_empty()).map(PathBuf::from) else {
        println!("cargo:warning=SEXOS_WEBKIT_BUILD is not set: Prism builds without its engine (run ports/webkit/build_webcore.sh)");
        return;
    };
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    let sysroot = env::var("SEXOS_SYSROOT").map(PathBuf::from).unwrap_or_else(|_| root.join("target/sexos-sysroot"));
    let engine = webkit.join("lib/libsexosengine.a");
    assert!(engine.exists(), "{} is missing: build the `webshot` target of ports/webkit first", engine.display());
    println!("cargo:rerun-if-changed={}", engine.display());
    println!("cargo:rustc-cfg=webkit");
    println!("cargo:rustc-link-search=native={}", webkit.join("lib").display());
    println!("cargo:rustc-link-search=native={}", sysroot.join("lib").display());
    // The C library is sex-libc, linked as a crate: nothing may pull in the sysroot's
    // copy by a "needs libc" note inside an object file.
    println!("cargo:rustc-link-arg=--no-dependent-libraries");
    // abort() says where it was called from (ports/webkit/host/SexOSAbort.c, in the engine).
    println!("cargo:rustc-link-arg=--wrap=abort");
    // The engine, then what it stands on (ports/webkit/cmake/OptionsSexOS.cmake names the
    // same set), then C++.
    for l in [
        "sexosengine",
        "xml2", "sqlite3", "jpeg", "png16", "z", "webpdemux", "webp", "sharpyuv",
        "cairo", "pixman-1", "fontconfig", "freetype", "harfbuzz-icu", "harfbuzz", "expat", "crypto",
        "icui18n", "icuuc", "icudata", "c++", "c++abi",
    ] {
        println!("cargo:rustc-link-lib=static={l}");
    }
}
