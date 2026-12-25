// SPDX-License-Identifier: GPL-3.0-only
//! On SexOS, link the NVK driver archive from $NVK_LIB_DIR (fork branch vendor/nvk-lib-<commit>).
//! The loader refuses code holding WRPKRU/XRSTOR bytes at any offset, and a RIP-relative
//! displacement can hold them by chance: the build script then links again with the sections in
//! another order (SEX_LAYOUT_SEED), which moves every displacement.
fn main() {
    println!("cargo:rerun-if-env-changed=NVK_LIB_DIR");
    println!("cargo:rerun-if-env-changed=SEX_LAYOUT_SEED");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("hermit") {
        let dir = std::env::var("NVK_LIB_DIR").expect("NVK_LIB_DIR = folder holding libvulkan_nouveau.a");
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-lib=static=vulkan_nouveau");
        println!("cargo:rerun-if-changed={dir}/libvulkan_nouveau.a");
        if let Some(seed) = std::env::var("SEX_LAYOUT_SEED").ok().filter(|s| !s.is_empty() && s != "0") {
            println!("cargo:rustc-link-arg-bins=--shuffle-sections=.rodata*={seed}");
            println!("cargo:rustc-link-arg-bins=--shuffle-sections=.text*={seed}");
        }
    }
}
