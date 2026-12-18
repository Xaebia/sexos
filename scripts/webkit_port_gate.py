#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Gate verifying WebKit in Kaleidoscope:
1. sex-libc WebKit blockers (TLS errno, pipe2, eventfd, strptime, clock_nanosleep,
   realpath, pthread_attr_getstack / sexos_jsc_stack_bounds, long double *l ABI).
2. Sysroot WebKit dependency recipes (scripts/sysroot_packages/webkit_deps.sh).
3. WPE/Minimal WebKit SexOS platform layer (ports/webkit/) compiles cleanly with
   clang++/clang, passes functional C ABI smoke test, and has 0 WRPKRU / fork().
4. Kaleidoscope (apps/web) wires EngineMode::{WebKit, RustFallback} and checks
   cleanly for x86_64-sex-std.json.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_sex_libc():
    lib_rs = (ROOT / "crates/sex-libc/src/lib.rs").read_text()
    if "#[thread_local]" not in lib_rs or "TEST_ERRNO" not in lib_rs:
        raise AssertionError("crates/sex-libc/src/lib.rs must implement thread-local __errno_location")

    posix_rs = (ROOT / "crates/sex-libc/src/posix.rs").read_text()
    for sym in ("fn pipe(", "fn pipe2(", "fn eventfd(", "fn eventfd_read(", "fn eventfd_write(",
                "fn nanosleep(", "fn clock_nanosleep(", "fn realpath("):
        if sym not in posix_rs:
            raise AssertionError(f"crates/sex-libc/src/posix.rs missing {sym}")

    time_rs = (ROOT / "crates/sex-libc/src/time.rs").read_text()
    if "fn strptime(" not in time_rs:
        raise AssertionError("crates/sex-libc/src/time.rs missing strptime")

    pext_rs = (ROOT / "crates/sex-libc/src/pthread_ext.rs").read_text()
    for sym in ("fn pthread_attr_getstack(", "fn sexos_jsc_stack_bounds("):
        if sym not in pext_rs:
            raise AssertionError(f"crates/sex-libc/src/pthread_ext.rs missing {sym}")

    math_rs = (ROOT / "crates/sex-libc/src/math.rs").read_text()
    for needle in ("fld tbyte ptr [rsp + 8]", "fn __fpclassifyl(", "fn __signbitl("):
        if needle not in math_rs:
            raise AssertionError(f"crates/sex-libc/src/math.rs missing x87 long double ABI item: {needle}")


def check_webkit_deps_script():
    script = ROOT / "scripts/sysroot_packages/webkit_deps.sh"
    if not script.is_file():
        raise AssertionError("missing scripts/sysroot_packages/webkit_deps.sh")
    r = subprocess.run(["bash", str(script), "--list"], cwd=ROOT, capture_output=True, text=True, check=True)
    expected = ("zlib", "libpng", "libjpeg-turbo", "libwebp", "freetype",
                "harfbuzz", "fontconfig", "cairo", "sqlite", "libxml2", "pixman", "glib-minimal")
    for pkg in expected:
        if pkg not in r.stdout:
            raise AssertionError(f"webkit_deps.sh --list missing {pkg}")
    text = script.read_text()
    if "sexos-toolchain.cmake" not in text or "sexos-cross.ini" not in text:
        raise AssertionError("webkit_deps.sh must reference sdk/cmake/sexos-toolchain.cmake and sdk/meson/sexos-cross.ini")


def check_ports_webkit():
    webkit_dir = ROOT / "ports/webkit"
    required = [
        "SexosWebView.h",
        "SexosWebView.cpp",
        "PlatformDisplaySexos.cpp",
        "NetworkSessionSexos.cpp",
        "WebProcessHostSexos.cpp",
        "sexos_jsc_platform.h",
        "glib_sexos_minimal.c",
        "CMakeLists.txt",
        "build_webkit.sh",
    ]
    for name in required:
        if not (webkit_dir / name).is_file():
            raise AssertionError(f"missing ports/webkit/{name}")

    for path in list(webkit_dir.glob("*.h")) + list(webkit_dir.glob("*.c")) + list(webkit_dir.glob("*.cpp")):
        src = path.read_text()
        code_no_comments = re.sub(r'/\*.*?\*/|//[^\n]*', '', src, flags=re.S)
        if re.search(r'\b(v?fork)\s*\(', code_no_comments):
            raise AssertionError(f"{path} must not call fork()/vfork()")
        if re.search(r'\bwrpkru\b', code_no_comments, re.I):
            raise AssertionError(f"{path} must not emit wrpkru")

    with tempfile.TemporaryDirectory() as tmp:
        bdir = Path(tmp) / "webkit-build"
        subprocess.run(["bash", str(webkit_dir / "build_webkit.sh"), "--host-check", str(bdir)],
                       cwd=ROOT, check=True)
        archive = bdir / "libwebkit_sexos.a"
        if not archive.is_file():
            raise AssertionError("build_webkit.sh did not produce libwebkit_sexos.a")

        # Compile and run a C++ smoke harness exercising SexosWebView + JSC non-signal hooks.
        smoke_cpp = Path(tmp) / "smoke.cpp"
        smoke_cpp.write_text(r'''
#include "SexosWebView.h"
#include "sexos_jsc_platform.h"
#include <cassert>
#include <cstring>

static int g_trap_called = 0;
static void on_trap(SexosWasmTrapCode code, uintptr_t, void *) {
    if (code == SEXOS_WASM_TRAP_OOB_MEMORY)
        g_trap_called += 1;
}

extern "C" int sexos_jsc_stack_bounds(void **out_origin, void **out_end) {
    static char dummy[4096];
    *out_end = dummy;
    *out_origin = dummy + sizeof(dummy);
    return 0;
}

int main() {
    void *origin = nullptr, *end = nullptr;
    assert(sexos_jsc_stack_bounds(&origin, &end) == 0);
    assert(origin > end);

    sexos_jsc_mutator_enter();
    sexos_jsc_safepoint_poll();
    sexos_jsc_mutator_leave();

    sexos_jsc_wasm_register_trap_handler(on_trap, nullptr);
    assert(sexos_jsc_wasm_bounds_check(0, 4, 64) == 1);
    assert(sexos_jsc_wasm_bounds_check(62, 4, 64) == 0);
    assert(g_trap_called == 1);
    assert(sexos_jsc_jit_write_protect(1) == 0);

    SexosWebView *view = sexos_webkit_create(800, 600, nullptr, nullptr);
    assert(view != nullptr);
    assert(sexos_webkit_load_html(view, "<title>Hello WebKit</title><p>SexOS</p>", "about:welcome") == 0);

    SexosWebStatus st{};
    sexos_webkit_get_status(view, &st);
    assert(std::strcmp(st.title, "Hello WebKit") == 0);
    assert(st.faulted == 0);

    SexosWebFrame frame{};
    assert(sexos_webkit_acquire_frame(view, &frame) == 0);
    assert(frame.pixels != nullptr);
    assert(frame.width == 800 && frame.height == 600);
    assert(frame.format == SEXOS_PIXEL_XRGB8888);

    SexosInputEvent scroll{};
    scroll.kind = SEXOS_INPUT_SCROLL;
    scroll.scroll_dy = 120;
    sexos_webkit_send_input(view, &scroll);
    sexos_webkit_get_status(view, &st);
    assert(st.scroll_y == 120);

    /* Without +net callback, network fetch must cleanly return SEXOS_NET_ERR_DENIED. */
    assert(sexos_webkit_navigate(view, "https://example.com/") == SEXOS_NET_ERR_DENIED);

    sexos_webkit_resize(view, 1024, 768);
    assert(sexos_webkit_acquire_frame(view, &frame) == 0);
    assert(frame.width == 1024 && frame.height == 768);

    sexos_webkit_tick(view, 10);
    sexos_webkit_destroy(view);
    return 0;
}
''')
        smoke_bin = Path(tmp) / "smoke"
        cxx = os.environ.get("HOST_CXX", "clang++")
        subprocess.run([
            cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{webkit_dir}", str(smoke_cpp), str(archive), "-o", str(smoke_bin)
        ], cwd=ROOT, check=True)
        subprocess.run([str(smoke_bin)], check=True)

        # Also compile a bare-metal x86_64 ELF object using sexos_jsc_platform.h +
        # SexosWebView.h ABI definitions and scan with scripts/key_bytes.py when llvm-readelf exists.
        elf_c = Path(tmp) / "elf_abi.c"
        elf_c.write_text('''
#include "SexosWebView.h"
int sexos_webkit_abi_probe(const SexosWebFrame *f, const SexosInputEvent *ev) {
    return (int)(f->width + f->height + ev->kind);
}
''')
        elf_o = Path(tmp) / "elf_abi.o"
        cc = os.environ.get("HOST_CC", "clang")
        subprocess.run([
            cc, "--target=x86_64-unknown-none-elf", "-ffreestanding", "-std=gnu11", "-O2",
            "-mno-red-zone", "-fPIC", f"-I{webkit_dir}", "-c", str(elf_c), "-o", str(elf_o)
        ], cwd=ROOT, check=True)
        if subprocess.run(["which", "llvm-readelf"], capture_output=True).returncode == 0:
            subprocess.run(["python3", str(ROOT / "scripts/key_bytes.py"), str(elf_o)], cwd=ROOT, check=True)

        # Compile and run Rust unit tests for engine selection, draw isolation, and multi-tab state.
        policy_bin = Path(tmp) / "webkit_policy_test"
        subprocess.run([
            "rustc", "--edition", "2021", "--test",
            str(ROOT / "apps/web/src/webkit_policy.rs"),
            "-o", str(policy_bin),
        ], cwd=ROOT, check=True)
        subprocess.run([str(policy_bin)], check=True)


def check_kaleidoscope_wiring(skip_cargo: bool):
    policy = (ROOT / "apps/web/src/webkit_policy.rs").read_text()
    wb = (ROOT / "apps/web/src/webkit_backend.rs").read_text()
    main_rs = (ROOT / "apps/web/src/main.rs").read_text()
    tabs_rs = (ROOT / "apps/web/src/tabs.rs").read_text()
    for sym in ("enum EngineMode", "WebKit", "RustFallback", "KALEIDOSCOPE_WEBKIT", "select_engine", "url_uses_rust_fallback", "should_blit_webkit"):
        if sym not in policy:
            raise AssertionError(f"apps/web/src/webkit_policy.rs missing {sym}")
    for sym in ("ScopedNetWindow", "AtomicPtr"):
        if sym not in wb:
            raise AssertionError(f"apps/web/src/webkit_backend.rs missing {sym}")
    for sym in ("mod webkit_backend;", "EngineMode::WebKit", "fallback_to_rust", "page_uses_webkit", "using_webkit"):
        if sym not in main_rs:
            raise AssertionError(f"apps/web/src/main.rs missing {sym}")
    if "page_uses_webkit" not in tabs_rs:
        raise AssertionError("apps/web/src/tabs.rs missing per-tab page_uses_webkit")
    if not skip_cargo:
        env = os.environ.copy()
        env.setdefault("CARGO_TARGET_DIR", "/tmp/sexos-mw4-webkit")
        subprocess.run([
            "cargo", "check", "--release",
            "--manifest-path", "apps/web/Cargo.toml",
            "--target", "x86_64-sex-std.json",
            "-Z", "build-std=std,panic_abort",
        ], cwd=ROOT, env=env, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-cargo", action="store_true", help="Skip cargo check on apps/web")
    args = p.parse_args()

    check_sex_libc()
    check_webkit_deps_script()
    check_ports_webkit()
    check_kaleidoscope_wiring(args.skip_cargo)
    print("[webkit.port.gate] PASS")


if __name__ == "__main__":
    main()
