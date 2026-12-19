// SPDX-License-Identifier: GPL-3.0-only
//! With the `nvk` feature, link Mesa NVK as a static archive (SexOS has no
//! Vulkan loader): `libvulkan_nouveau.a` from `SEXOS_NVK_LIB_DIR`. It must
//! export `vk_icdGetInstanceProcAddr`, the entry wgpu takes (vendor/wgpu-sexos).
fn main() {
    println!("cargo:rerun-if-env-changed=SEXOS_NVK_LIB_DIR");
    if std::env::var_os("CARGO_FEATURE_NVK").is_none() {
        return;
    }
    if let Some(dir) = std::env::var_os("SEXOS_NVK_LIB_DIR") {
        println!("cargo:rustc-link-search=native={}", std::path::Path::new(&dir).display());
    }
    println!("cargo:rustc-link-lib=static=vulkan_nouveau");
    // The archive's private Rust std records `pthread` and `dl` as dependent
    // libraries (.deplibs); sex-libc provides those calls, there are no such
    // archives on SexOS.
    println!("cargo:rustc-link-arg-bins=--no-dependent-libraries");
}
