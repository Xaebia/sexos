// SPDX-License-Identifier: GPL-3.0-only
//! On SexOS, link the NVK driver archive from $NVK_LIB_DIR (fork branch vendor/nvk-lib-<commit>).
fn main() {
    println!("cargo:rerun-if-env-changed=NVK_LIB_DIR");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("hermit") {
        let dir = std::env::var("NVK_LIB_DIR").expect("NVK_LIB_DIR = folder holding libvulkan_nouveau.a");
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-lib=static=vulkan_nouveau");
        println!("cargo:rerun-if-changed={dir}/libvulkan_nouveau.a");
    }
}
