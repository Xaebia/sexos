// Asks the loader for an 8 MiB stack: layout recurses per nesting level, and page
// scripts call back into it.
//
// The loader refuses code holding WRPKRU/XRSTOR bytes at any offset, and a RIP-relative
// displacement can hold them by chance. The build then links again with the read-only
// data and functions in another order (SEX_LAYOUT_SEED), which moves every displacement.
use std::path::PathBuf;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(sexos_webkit)");
    println!("cargo:rustc-link-arg-bins=-zstack-size=8388608");
    println!("cargo:rerun-if-env-changed=SEX_LAYOUT_SEED");
    println!("cargo:rerun-if-env-changed=SEXOS_WEBKIT_LIB");
    println!("cargo:rerun-if-env-changed=SEXOS_SYSROOT");
    println!("cargo:rerun-if-env-changed=KALEIDOSCOPE_WEBKIT");

    if let Some(seed) = std::env::var("SEX_LAYOUT_SEED").ok().filter(|s| !s.is_empty() && s != "0") {
        println!("cargo:rustc-link-arg-bins=--shuffle-sections=.rodata*={seed}");
        // A call between functions can hold them too: move the functions as well.
        println!("cargo:rustc-link-arg-bins=--shuffle-sections=.text*={seed}");
    }

    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("x86_64-sex-std") {
        let mut lib_dir: Option<PathBuf> = std::env::var_os("SEXOS_WEBKIT_LIB").map(PathBuf::from);
        if lib_dir.is_none() {
            if let Some(sysroot) = std::env::var_os("SEXOS_SYSROOT") {
                let candidate = PathBuf::from(sysroot).join("lib");
                if candidate.join("libwebkit_sexos.a").is_file() {
                    lib_dir = Some(candidate);
                }
            }
        }
        if let Some(dir) = lib_dir.filter(|d| d.join("libwebkit_sexos.a").is_file()) {
            let disabled = std::env::var("KALEIDOSCOPE_WEBKIT")
                .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
                .unwrap_or(false);
            if !disabled {
                println!("cargo:rustc-cfg=sexos_webkit");
                println!("cargo:rustc-link-search=native={}", dir.display());
                println!("cargo:rustc-link-lib=static=webkit_sexos");
                if dir.join("libc++.a").is_file() {
                    println!("cargo:rustc-link-lib=static=c++");
                }
                if dir.join("libc++abi.a").is_file() {
                    println!("cargo:rustc-link-lib=static=c++abi");
                }
            }
        }
    }
}
