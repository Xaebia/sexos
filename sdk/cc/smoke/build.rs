// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
// The way -sys crates build their C: plain cc::Build, nothing SexOS-specific.
fn main() {
    cc::Build::new().file("c/smoke.c").compile("smoke_c");
    if std::env::var_os("SEXOS_CC_SMOKE_CXX").is_some() {
        cc::Build::new().cpp(true).std("c++20").file("c/smoke.cpp").compile("smoke_cxx");
        println!("cargo:rustc-cfg=smoke_cxx");
    }
    println!("cargo::rustc-check-cfg=cfg(smoke_cxx)");
    println!("cargo:rerun-if-env-changed=SEXOS_CC_SMOKE_CXX");
}
