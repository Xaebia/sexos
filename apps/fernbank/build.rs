// SPDX-License-Identifier: GPL-3.0-only
//! With the `nvk` feature, link Mesa NVK as a static archive (SexOS has no
//! Vulkan loader): `libvulkan_nouveau.a` from `SEXOS_NVK_LIB_DIR`. It must
//! export `vk_icdGetInstanceProcAddr`, the entry wgpu takes (vendor/wgpu-sexos).
//
//! The loader refuses code holding WRPKRU/XRSTOR bytes at any offset
//! (`scripts/key_bytes.py`); a RIP-relative displacement can hold them by
//! chance. Link again with `SEX_LAYOUT_SEED=1,2,...` until it is clean: that
//! moves every function and every piece of read-only data.
fn main() {
    println!("cargo:rerun-if-env-changed=SEXOS_NVK_LIB_DIR");
    println!("cargo:rerun-if-env-changed=SEX_LAYOUT_SEED");
    if let Some(seed) = std::env::var("SEX_LAYOUT_SEED").ok().filter(|s| !s.is_empty() && s != "0") {
        println!("cargo:rustc-link-arg-bins=--shuffle-sections=.rodata*={seed}");
        println!("cargo:rustc-link-arg-bins=--shuffle-sections=.text*={seed}");
    }
    if std::env::var_os("CARGO_FEATURE_NVK").is_none() {
        return;
    }
    if let Some(dir) = std::env::var_os("SEXOS_NVK_LIB_DIR") {
        println!("cargo:rustc-link-search=native={}", std::path::Path::new(&dir).display());
    }
    println!("cargo:rustc-link-lib=static=vulkan_nouveau");
}
