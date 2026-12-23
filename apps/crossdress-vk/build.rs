// SPDX-License-Identifier: GPL-3.0-only
//! With the `nvk` feature, link Mesa NVK as a static archive (SexOS has no Vulkan
//! loader): `libvulkan_nouveau.a` from `SEXOS_NVK_LIB_DIR`.
//!
//! `CROSSDRESS_VK_TRIANGLE` names a built `vk_triangle.exe`
//! (crates/sex-crossdress-vk/guest/test/build.sh); it becomes the program that runs
//! when no path is given. Without it the built-in program is empty.
//!
//! The loader refuses code holding WRPKRU/XRSTOR bytes at any offset
//! (`scripts/key_bytes.py`); link again with `SEX_LAYOUT_SEED=1,2,...` until clean.
use std::{env, fs, path::Path};

fn main() {
    println!("cargo:rerun-if-env-changed=SEXOS_NVK_LIB_DIR");
    println!("cargo:rerun-if-env-changed=SEX_LAYOUT_SEED");
    println!("cargo:rerun-if-env-changed=CROSSDRESS_VK_TRIANGLE");
    let out = Path::new(&env::var_os("OUT_DIR").unwrap()).join("vk_triangle.exe");
    match env::var_os("CROSSDRESS_VK_TRIANGLE").filter(|p| !p.is_empty()) {
        Some(p) => {
            println!("cargo:rerun-if-changed={}", Path::new(&p).display());
            fs::copy(&p, &out).expect("CROSSDRESS_VK_TRIANGLE cannot be read");
        }
        None => fs::write(&out, b"").unwrap(),
    }
    if let Some(seed) = env::var("SEX_LAYOUT_SEED").ok().filter(|s| !s.is_empty() && s != "0") {
        println!("cargo:rustc-link-arg-bins=--shuffle-sections=.rodata*={seed}");
        println!("cargo:rustc-link-arg-bins=--shuffle-sections=.text*={seed}");
    }
    if env::var_os("CARGO_FEATURE_NVK").is_none() { return; }
    if let Some(dir) = env::var_os("SEXOS_NVK_LIB_DIR") {
        println!("cargo:rustc-link-search=native={}", Path::new(&dir).display());
    }
    println!("cargo:rustc-link-lib=static=vulkan_nouveau");
}
