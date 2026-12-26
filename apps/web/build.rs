// Asks the loader for an 8 MiB stack: layout recurses per nesting level, and page
// scripts call back into it.
//
// The loader refuses code holding WRPKRU/XRSTOR bytes at any offset, and a RIP-relative
// displacement can hold them by chance. The build then links again with the read-only
// data and functions in another order (SEX_LAYOUT_SEED), which moves every displacement.
use std::path::PathBuf;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(sexos_webkit)");
    println!("cargo:rustc-check-cfg=cfg(sexos_jsc)");
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("sex") {
        println!("cargo:rustc-link-arg-bins=-zstack-size=8388608");
    }
    println!("cargo:rerun-if-env-changed=SEX_LAYOUT_SEED");
    println!("cargo:rerun-if-env-changed=SEXOS_WEBKIT_LIB");
    println!("cargo:rerun-if-env-changed=SEXOS_JSC_LIB_DIR");
    println!("cargo:rerun-if-env-changed=SEXOS_SYSROOT");
    println!("cargo:rerun-if-env-changed=KALEIDOSCOPE_WEBKIT");

    if let Some(seed) = std::env::var("SEX_LAYOUT_SEED").ok().filter(|s| !s.is_empty() && s != "0") {
        println!("cargo:rustc-link-arg-bins=--shuffle-sections=.rodata*={seed}");
        // A call between functions can hold them too: move the functions as well.
        println!("cargo:rustc-link-arg-bins=--shuffle-sections=.text*={seed}");
    }

    if !target.contains("x86_64-sex-std") {
        return;
    }

    let sysroot_lib = std::env::var_os("SEXOS_SYSROOT")
        .map(|s| PathBuf::from(s).join("lib"));

    // Link real WebKit JavaScriptCore (ports/jsc) when built and supplied.
    let jsc_dir = std::env::var_os("SEXOS_JSC_LIB_DIR")
        .map(PathBuf::from)
        .or_else(|| sysroot_lib.clone());
    if let Some(dir) = jsc_dir.filter(|d| {
        d.join("libsexos_jsc_bridge.a").is_file()
            && d.join("libJavaScriptCore.a").is_file()
            && d.join("libWTF.a").is_file()
            && d.join("libbmalloc.a").is_file()
    }) {
        println!("cargo:rustc-cfg=sexos_jsc");
        // x86_64-sex-std.json invokes `rust-lld` directly (gnu-lld flavor, no `-Wl,`).
        // Wrap JSC/WTF/bmalloc/ICU/libc++ in `--start-group ... --end-group` so
        // mutual static-archive dependencies resolve cleanly across passes.
        println!("cargo:rustc-link-arg-bins=--start-group");
        println!("cargo:rustc-link-arg-bins=-L{}", dir.display());
        for core_lib in ["sexos_jsc_bridge", "JavaScriptCore"] {
            println!("cargo:rustc-link-arg-bins=-l{core_lib}");
        }
        if dir.join("libJavaScriptCoreJIT.a").is_file() {
            println!("cargo:rustc-link-arg-bins=-lJavaScriptCoreJIT");
        }
        if dir.join("libLowLevelInterpreterLib.a").is_file() {
            println!("cargo:rustc-link-arg-bins=-lLowLevelInterpreterLib");
        }
        for core_lib in ["WTF", "bmalloc"] {
            println!("cargo:rustc-link-arg-bins=-l{core_lib}");
        }
        let mut seen_roots = Vec::new();
        let mut added_deps = Vec::new();
        for lib_root in [Some(dir), sysroot_lib.clone()].into_iter().flatten() {
            if seen_roots.iter().any(|r| r == &lib_root) {
                continue;
            }
            println!("cargo:rustc-link-arg-bins=-L{}", lib_root.display());
            for dep in ["icui18n", "icuuc", "icudata", "c++", "c++abi"] {
                if !added_deps.contains(&dep) && lib_root.join(format!("lib{dep}.a")).is_file() {
                    println!("cargo:rustc-link-arg-bins=-l{dep}");
                    added_deps.push(dep);
                }
            }
            seen_roots.push(lib_root);
        }
        println!("cargo:rustc-link-arg-bins=--end-group");
    }

    // Only link WPE WebKit when the genuine upstream WPE WebKit archive is present (no stand-in).
    let webkit_dir = std::env::var_os("SEXOS_WEBKIT_LIB")
        .map(PathBuf::from)
        .or(sysroot_lib);
    if let Some(dir) = webkit_dir.filter(|d| {
        d.join("libwebkit_sexos.a").is_file() && d.join("libWPEWebKit-2.0.a").is_file()
    }) {
        let disabled = std::env::var("KALEIDOSCOPE_WEBKIT")
            .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
            .unwrap_or(false);
        if !disabled {
            println!("cargo:rustc-cfg=sexos_webkit");
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-lib=static=webkit_sexos");
            println!("cargo:rustc-link-lib=static=WPEWebKit-2.0");
            if dir.join("libc++.a").is_file() {
                println!("cargo:rustc-link-lib=static=c++");
            }
            if dir.join("libc++abi.a").is_file() {
                println!("cargo:rustc-link-lib=static=c++abi");
            }
        }
    }
}
