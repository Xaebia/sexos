#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Gate verifying WebKit/JavaScriptCore readiness in Kaleidoscope:
1. sex-libc / sex-std WebKit & JSC blockers (TLS errno, pipe2, eventfd, strptime,
   tzname/tzset, clock_nanosleep, realpath, statvfs/fstatvfs, pthread_getattr_np /
   pthread_attr_getstack / sexos_jsc_stack_bounds, long double *l ABI, weak <threads.h>).
2. Genuine sysroot dependency recipes (scripts/sysroot_packages/webkit_deps.sh).
3. Real upstream JavaScriptCore port (ports/jsc/ + sexos_jsc_bridge.{h,cpp} +
   sexos_jsc_platform.h) compiles cleanly with clang++ (-Wall -Wextra -Werror), passes
   C++20 ABI smoke test, and has 0 WRPKRU / fork(), with NO 5x7 ASCII stand-in left.
4. Kaleidoscope (apps/web) wires cfg(sexos_jsc) + cfg(sexos_webkit) cleanly and keeps
   EngineMode::WebKit OFF by default until full WPE WebCore (is_full_engine()) exists.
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
    if "#[thread_local]" not in lib_rs or "TEST_ERRNO" not in lib_rs or 'feature(linkage)' not in lib_rs:
        raise AssertionError("crates/sex-libc/src/lib.rs must implement TLS __errno_location and feature(linkage)")

    posix_rs = (ROOT / "crates/sex-libc/src/posix.rs").read_text()
    for sym in ("fn pipe(", "fn pipe2(", "fn eventfd(", "fn eventfd_read(", "fn eventfd_write(",
                "fn nanosleep(", "fn clock_nanosleep(", "fn realpath("):
        if sym not in posix_rs:
            raise AssertionError(f"crates/sex-libc/src/posix.rs missing {sym}")

    pext_all = (ROOT / "crates/sex-libc/src/posix_ext.rs").read_text()
    for sym in ("fn statvfs(", "fn fstatvfs("):
        if sym not in pext_all:
            raise AssertionError(f"crates/sex-libc/src/posix_ext.rs missing {sym}")

    sys_rs = (ROOT / "crates/sex-std/src/sys.rs").read_text()
    for sym in ("fn sys_sexos_main_stack(", "fn sys_sexos_statfs("):
        if sym not in sys_rs:
            raise AssertionError(f"crates/sex-std/src/sys.rs missing {sym}")

    time_rs = (ROOT / "crates/sex-libc/src/time.rs").read_text()
    for sym in ("fn strptime(", "static mut tzname:", "static mut daylight:", "static mut timezone:", "fn tzset("):
        if sym not in time_rs:
            raise AssertionError(f"crates/sex-libc/src/time.rs missing {sym}")

    pext_rs = (ROOT / "crates/sex-libc/src/pthread_ext.rs").read_text()
    for sym in ("fn pthread_attr_getstack(", "fn sexos_jsc_stack_bounds("):
        if sym not in pext_rs:
            raise AssertionError(f"crates/sex-libc/src/pthread_ext.rs missing {sym}")

    misc_rs = (ROOT / "crates/sex-libc/src/misc_ext.rs").read_text()
    if 'linkage = "weak"' not in misc_rs:
        raise AssertionError("crates/sex-libc/src/misc_ext.rs must mark C11 <threads.h> symbols weak")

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
                "harfbuzz", "fontconfig", "cairo", "sqlite", "libxml2", "pixman")
    for pkg in expected:
        if pkg not in r.stdout:
            raise AssertionError(f"webkit_deps.sh --list missing {pkg}")
    if "glib-minimal" in r.stdout:
        raise AssertionError("webkit_deps.sh must not contain fake glib-minimal stand-in")
    text = script.read_text()
    if "sexos-toolchain.cmake" not in text or "sexos-cross.ini" not in text:
        raise AssertionError("webkit_deps.sh must reference sdk/cmake/sexos-toolchain.cmake and sdk/meson/sexos-cross.ini")


def check_no_fake_webkit_standin():
    wk_dir = ROOT / "ports/webkit"
    if wk_dir.exists() and not (wk_dir / "build_webcore.sh").is_file():
        raise AssertionError("ports/webkit stand-in directory must be retired in favor of ports/jsc")
    if (ROOT / "scripts/sysroot_packages/glib-minimal.sh").exists():
        raise AssertionError("scripts/sysroot_packages/glib-minimal.sh stand-in must be retired")
    if (ROOT / ".github/workflows/webkit.yml").exists():
        raise AssertionError(".github/workflows/webkit.yml stand-in workflow must be retired in favor of jsc.yml")


def check_ports_jsc():
    jsc_dir = ROOT / "ports/jsc"
    required = [
        "README.md",
        "PlatformSexOS.cmake",
        "build_jsc.sh",
        "sexos.py",
        "sexos_jsc_platform.h",
        "sexos_jsc_bridge.h",
        "sexos_jsc_bridge.cpp",
        "sexos_host_platform.h",
        "sexos_host_platform.cpp",
        "smoke_eval.c",
    ]
    for name in required:
        if not (jsc_dir / name).is_file():
            raise AssertionError(f"missing ports/jsc/{name}")

    for path in list(jsc_dir.glob("*.h")) + list(jsc_dir.glob("*.c")) + list(jsc_dir.glob("*.cpp")):
        src = path.read_text()
        code_no_comments = re.sub(r'/\*.*?\*/|//[^\n]*', '', src, flags=re.S)
        if re.search(r'\b(v?fork)\s*\(', code_no_comments):
            raise AssertionError(f"{path} must not call fork()/vfork()")
        if re.search(r'\bwrpkru\b', code_no_comments, re.I):
            raise AssertionError(f"{path} must not emit wrpkru")

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        hdr_inc = os.environ.get("SEXOS_JSC_HEADERS")
        if not hdr_inc:
            # Minimal upstream JSC C-API declarations in an ephemeral temp dir so host CI
            # syntax/ABI-checks sexos_jsc_bridge.cpp when WebKit checkout isn't cached locally.
            jsc_hdr_dir = tdir / "hdr/JavaScriptCore"
            jsc_hdr_dir.mkdir(parents=True)
            (jsc_hdr_dir / "JavaScript.h").write_text(r'''
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef const struct OpaqueJSContextGroup* JSContextGroupRef;
typedef const struct OpaqueJSContext* JSContextRef;
typedef struct OpaqueJSContext* JSGlobalContextRef;
typedef struct OpaqueJSString* JSStringRef;
typedef struct OpaqueJSClass* JSClassRef;
typedef const struct OpaqueJSValue* JSValueRef;
typedef struct OpaqueJSValue* JSObjectRef;
typedef unsigned JSPropertyAttributes;
typedef JSValueRef (*JSObjectCallAsFunctionCallback)(
    JSContextRef ctx, JSObjectRef function, JSObjectRef thisObject,
    size_t argumentCount, const JSValueRef arguments[], JSValueRef* exception);
typedef struct {
    int version;
    unsigned attributes;
    const char* className;
    JSClassRef parentClass;
    const void* staticValues;
    const void* staticFunctions;
    void* initialize;
    void* finalize;
    void* hasProperty;
    void* getProperty;
    void* setProperty;
    void* deleteProperty;
    void* getPropertyNames;
    JSObjectCallAsFunctionCallback callAsFunction;
    void* callAsConstructor;
    void* hasInstance;
    void* convertToType;
} JSClassDefinition;
extern const JSClassDefinition kJSClassDefinitionEmpty;
JSContextGroupRef JSContextGroupCreate(void);
void JSContextGroupRelease(JSContextGroupRef);
JSGlobalContextRef JSGlobalContextCreateInGroup(JSContextGroupRef, JSClassRef);
void JSGlobalContextRelease(JSGlobalContextRef);
JSObjectRef JSContextGetGlobalObject(JSContextRef);
JSClassRef JSClassCreate(const JSClassDefinition*);
void JSClassRelease(JSClassRef);
JSObjectRef JSObjectMake(JSContextRef, JSClassRef, void*);
void* JSObjectGetPrivate(JSObjectRef);
void JSObjectSetProperty(JSContextRef, JSObjectRef, JSStringRef, JSValueRef, JSPropertyAttributes, JSValueRef*);
JSStringRef JSStringCreateWithUTF8CString(const char*);
void JSStringRelease(JSStringRef);
size_t JSStringGetMaximumUTF8CStringSize(JSStringRef);
size_t JSStringGetUTF8CString(JSStringRef, char*, size_t);
JSValueRef JSEvaluateScript(JSContextRef, JSStringRef, JSObjectRef, JSStringRef, int, JSValueRef*);
JSValueRef JSValueMakeString(JSContextRef, JSStringRef);
JSValueRef JSValueMakeUndefined(JSContextRef);
JSStringRef JSValueToStringCopy(JSContextRef, JSValueRef, JSValueRef*);
void JSGarbageCollect(JSContextRef);
#ifdef __cplusplus
}
#endif
''')
            hdr_inc = str(tdir / "hdr")

        cxx = os.environ.get("HOST_CXX", "clang++")
        cc = os.environ.get("HOST_CC", "clang")
        bridge_o = tdir / "sexos_jsc_bridge.o"
        host_o = tdir / "sexos_host_platform.o"
        smoke_eval_o = tdir / "smoke_eval.o"
        subprocess.run([
            cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{jsc_dir}", f"-I{hdr_inc}",
            "-c", str(jsc_dir / "sexos_jsc_bridge.cpp"),
            "-o", str(bridge_o),
        ], cwd=ROOT, check=True)
        subprocess.run([
            cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{jsc_dir}",
            "-c", str(jsc_dir / "sexos_host_platform.cpp"),
            "-o", str(host_o),
        ], cwd=ROOT, check=True)
        subprocess.run([
            cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{jsc_dir}",
            "-c", str(jsc_dir / "smoke_eval.c"),
            "-o", str(smoke_eval_o),
        ], cwd=ROOT, check=True)

        jsc_mock_cpp = tdir / "jsc_mock.cpp"
        jsc_mock_cpp.write_text(r'''
#include <JavaScriptCore/JavaScript.h>
#include <algorithm>
#include <cstring>
#include <string>

const JSClassDefinition kJSClassDefinitionEmpty{};
struct OpaqueJSContextGroup { int dummy; };
struct OpaqueJSContext { int dummy; };
struct OpaqueJSClass { JSObjectCallAsFunctionCallback fn; };
struct OpaqueJSValue { void *priv; std::string str; };
struct OpaqueJSString { std::string s; };
static OpaqueJSContextGroup g_grp{1};
static OpaqueJSContext g_ctx{1};
static OpaqueJSValue g_global{nullptr, "[global]"};

extern "C" {
JSContextGroupRef JSContextGroupCreate(void) { return &g_grp; }
void JSContextGroupRelease(JSContextGroupRef) {}
JSGlobalContextRef JSGlobalContextCreateInGroup(JSContextGroupRef, JSClassRef) { return &g_ctx; }
void JSGlobalContextRelease(JSGlobalContextRef) {}
JSObjectRef JSContextGetGlobalObject(JSContextRef) { return &g_global; }
JSClassRef JSClassCreate(const JSClassDefinition *d) { return new OpaqueJSClass{d->callAsFunction}; }
void JSClassRelease(JSClassRef c) { delete c; }
JSObjectRef JSObjectMake(JSContextRef, JSClassRef, void *p) { return new OpaqueJSValue{p, ""}; }
void *JSObjectGetPrivate(JSObjectRef o) { return o ? o->priv : nullptr; }
void JSObjectSetProperty(JSContextRef, JSObjectRef, JSStringRef, JSValueRef v, JSPropertyAttributes, JSValueRef *) { delete const_cast<OpaqueJSValue*>(v); }
JSStringRef JSStringCreateWithUTF8CString(const char *s) { return new OpaqueJSString{s ? s : ""}; }
void JSStringRelease(JSStringRef s) { delete s; }
size_t JSStringGetMaximumUTF8CStringSize(JSStringRef s) { return s->s.size() + 1; }
size_t JSStringGetUTF8CString(JSStringRef s, char *buf, size_t max) {
    size_t n = std::min(max ? max - 1 : 0, s->s.size());
    std::memcpy(buf, s->s.data(), n);
    buf[n] = '\0';
    return n + 1;
}
JSValueRef JSEvaluateScript(JSContextRef, JSStringRef src, JSObjectRef, JSStringRef, int, JSValueRef *) {
    if (src->s == "1 + 2") return new OpaqueJSValue{nullptr, "3"};
    if (src->s == "6 * 7") return new OpaqueJSValue{nullptr, "42"};
    return new OpaqueJSValue{nullptr, "ok"};
}
JSValueRef JSValueMakeString(JSContextRef, JSStringRef s) { return new OpaqueJSValue{nullptr, s->s}; }
JSValueRef JSValueMakeUndefined(JSContextRef) { return new OpaqueJSValue{nullptr, "undefined"}; }
JSStringRef JSValueToStringCopy(JSContextRef, JSValueRef v, JSValueRef *) {
    auto *res = new OpaqueJSString{v ? v->str : ""};
    delete const_cast<OpaqueJSValue*>(v);
    return res;
}
void JSGarbageCollect(JSContextRef) {}
}
''')
        mock_o = tdir / "jsc_mock.o"
        subprocess.run([
            cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{hdr_inc}", "-c", str(jsc_mock_cpp), "-o", str(mock_o),
        ], cwd=ROOT, check=True)

        smoke_eval_bin = tdir / "smoke_eval"
        subprocess.run([
            cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            str(smoke_eval_o), str(bridge_o), str(host_o), str(mock_o), "-o", str(smoke_eval_bin),
        ], cwd=ROOT, check=True)
        subprocess.run([str(smoke_eval_bin)], check=True)

        smoke_cpp = tdir / "smoke.cpp"
        smoke_cpp.write_text(r'''
#include "sexos_jsc_bridge.h"
#include "sexos_jsc_platform.h"
#include "sexos_host_platform.h"
#include <cassert>
#include <cstring>

static int g_trap_called = 0;
static void on_trap(SexosWasmTrapCode code, uintptr_t, void *) {
    if (code == SEXOS_WASM_TRAP_OOB_MEMORY)
        g_trap_called += 1;
}

static int g_host_fetch_called = 0;
static int g_host_present_called = 0;
static int32_t on_host_fetch(void *, const char *, const char *, const char *, char *out, size_t cap, size_t *out_len) {
    g_host_fetch_called += 1;
    const char *msg = "host-ok";
    size_t n = std::strlen(msg);
    if (out_len) *out_len = n;
    if (out && cap > n) std::memcpy(out, msg, n + 1);
    return 0;
}
static int32_t on_host_present(void *, const uint32_t *, uint32_t w, uint32_t h, uint32_t stride) {
    if (w > 0 && h > 0 && stride >= w)
        g_host_present_called += 1;
    return 0;
}
static uint64_t on_host_now_ms(void *) { return 4242; }

int main() {
    assert(sexos_jsc_is_available() == 1);
    assert(std::strstr(sexos_jsc_runtime_version(), "jsc") != nullptr);
    assert(sexos_webcore_is_full_engine() == 0);
    sexos_jsc_wasm_register_trap_handler(on_trap, nullptr);
    assert(sexos_jsc_wasm_bounds_check(0, 8, 4096) == 1);
    assert(sexos_jsc_wasm_bounds_check(4092, 8, 4096) == 0);
    assert(g_trap_called == 1);

    SexosJscVm *vm = sexos_jsc_create(nullptr, nullptr);
    assert(vm != nullptr);
    char out[128]{};
    size_t out_len = 0;
    assert(sexos_jsc_eval_script(vm, "1 + 2", "about:engine", 1, out, sizeof(out), &out_len) == 0);
    assert(std::strcmp(out, "3") == 0);
    assert(sexos_jsc_eval(vm, "6 * 7", "about:engine", out, sizeof(out), &out_len) == 0);
    assert(std::strcmp(out, "42") == 0);
    assert(sexos_jsc_gc(vm) == 0);
    sexos_jsc_destroy(vm);

    assert(sexos_wtf_page_size() >= 4096);
    void *vm_ptr = sexos_wtf_vm_reserve(4096);
    assert(vm_ptr != nullptr);
    assert(sexos_wtf_vm_commit(vm_ptr, 4096) == 0);
    std::memset(vm_ptr, 0xAB, 4096);
    assert(sexos_wtf_vm_decommit(vm_ptr, 4096) == 0);
    sexos_wtf_vm_release(vm_ptr, 4096);
    void *s_orig = nullptr, *s_end = nullptr;
    assert(sexos_wtf_thread_stack_bounds(&s_orig, &s_end) == 0);
    assert(s_orig != nullptr && sexos_wtf_current_thread_id() != 0);

    SexosHostPlatformHooks hooks{nullptr, on_host_fetch, on_host_present, on_host_now_ms};
    assert(sexos_host_platform_init(&hooks) == 0);
    assert(sexos_host_platform_now_ms() == 4242);
    assert(sexos_host_platform_fetch("GET", "https://example.com/", "", out, sizeof(out), &out_len) == 0);
    assert(std::strcmp(out, "host-ok") == 0 && g_host_fetch_called == 1);
    SexosPlatformDisplay *disp = sexos_platform_display_create(1280, 720, 100);
    assert(disp != nullptr);
    uint32_t px[4]{1, 2, 3, 4};
    assert(sexos_platform_display_present(disp, px, 2, 2, 2) == 0 && g_host_present_called == 1);
    sexos_platform_display_destroy(disp);
    assert(sexos_host_platform_status(out, sizeof(out), &out_len) == 0);
    assert(std::strstr(out, "full_engine=0") != nullptr);
    return 0;
}
''')
        smoke_bin = tdir / "smoke"
        subprocess.run([
            cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{jsc_dir}", f"-I{hdr_inc}", str(smoke_cpp), str(bridge_o), str(host_o), str(mock_o), "-o", str(smoke_bin),
        ], cwd=ROOT, check=True)
        subprocess.run([str(smoke_bin)], check=True)

        # Bare-metal x86_64 ELF ABI object check + scripts/key_bytes.py WRPKRU scan.
        elf_c = tdir / "elf_abi.c"
        elf_c.write_text('''
#include "sexos_jsc_bridge.h"
#include "sexos_jsc_platform.h"
int sexos_jsc_abi_probe(void) {
    return (int)SEXOS_WASM_TRAP_OOB_MEMORY + sexos_jsc_jit_write_protect(0);
}
''')
        elf_o = tdir / "elf_abi.o"
        cc = os.environ.get("HOST_CC", "clang")
        subprocess.run([
            cc, "--target=x86_64-unknown-none-elf", "-ffreestanding", "-std=gnu11", "-O2",
            "-mno-red-zone", "-fPIC", f"-I{jsc_dir}", "-c", str(elf_c), "-o", str(elf_o)
        ], cwd=ROOT, check=True)
        if subprocess.run(["which", "llvm-readelf"], capture_output=True).returncode == 0:
            subprocess.run(["python3", str(ROOT / "scripts/key_bytes.py"), str(elf_o)], cwd=ROOT, check=True)

        # Compile and run Rust unit tests for engine selection, draw isolation, and multi-tab state.
        policy_bin = tdir / "webkit_policy_test"
        subprocess.run([
            "rustc", "--edition", "2021", "--test",
            str(ROOT / "apps/web/src/webkit_policy.rs"),
            "-o", str(policy_bin),
        ], cwd=ROOT, check=True)
        subprocess.run([str(policy_bin)], check=True)


def check_kaleidoscope_wiring(skip_cargo: bool):
    build_sh = (ROOT / "ports/jsc/build_jsc.sh").read_text()
    for sub in ("JavaScriptCoreJIT", "LowLevelInterpreterLib", "libJavaScriptCoreJIT.a"):
        if sub not in build_sh:
            raise AssertionError(f"ports/jsc/build_jsc.sh must archive {sub}")
    build_rs = (ROOT / "apps/web/build.rs").read_text()
    if "libWPEWebKit-2.0.a" not in build_rs or "libsexos_jsc_bridge.a" not in build_rs or "libJavaScriptCoreJIT.a" not in build_rs:
        raise AssertionError("apps/web/build.rs must require real libWPEWebKit-2.0.a and support libsexos_jsc_bridge.a + libJavaScriptCoreJIT.a")
    policy = (ROOT / "apps/web/src/webkit_policy.rs").read_text()
    wb = (ROOT / "apps/web/src/webkit_backend.rs").read_text()
    main_rs = (ROOT / "apps/web/src/main.rs").read_text()
    tabs_rs = (ROOT / "apps/web/src/tabs.rs").read_text()
    for sym in ("enum EngineMode", "WebKit", "RustFallback", "KALEIDOSCOPE_WEBKIT", "select_engine", "url_uses_rust_fallback", "should_blit_webkit"):
        if sym not in policy:
            raise AssertionError(f"apps/web/src/webkit_policy.rs missing {sym}")
    for sym in ("ScopedNetWindow", "AtomicPtr", "struct JscSession", "sexos_jsc_eval_script", "sexos_host_platform_status", "sexos_webcore_is_full_engine"):
        if sym not in wb:
            raise AssertionError(f"apps/web/src/webkit_backend.rs missing {sym}")
    for sym in ("mod webkit_backend;", "EngineMode::WebKit", "fallback_to_rust", "page_uses_webkit", "using_webkit", "JscSession", "jsc_smoke"):
        if sym not in main_rs:
            raise AssertionError(f"apps/web/src/main.rs missing {sym}")
    if "page_uses_webkit" not in tabs_rs:
        raise AssertionError("apps/web/src/tabs.rs missing per-tab page_uses_webkit")
    if not skip_cargo:
        env = os.environ.copy()
        env.setdefault("CARGO_TARGET_DIR", "/tmp/sexos-mw4-webkit")
        if not env.get("__CARGO_TESTS_ONLY_SRC_ROOT"):
            env["__CARGO_TESTS_ONLY_SRC_ROOT"] = subprocess.check_output(
                [sys.executable, str(ROOT / "scripts/sex_std_source.py")],
                cwd=ROOT, text=True,
            ).strip()
        subprocess.run([
            "cargo", "check", "--locked", "--release",
            "--manifest-path", "apps/web/Cargo.toml",
            "--target", "x86_64-sex-std.json",
            "-Z", "build-std=std,panic_abort",
            "-Z", "build-std-features=compiler-builtins-mem",
        ], cwd=ROOT, env=env, check=True)
        subprocess.run([
            "cargo", "check", "--locked", "--release",
            "--manifest-path", "apps/web/Cargo.toml",
            "--target", "x86_64-sex-app.json",
            "-Z", "build-std=core,alloc",
            "-Z", "build-std-features=compiler-builtins-mem",
        ], cwd=ROOT, env=env, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-cargo", action="store_true", help="Skip cargo check on apps/web")
    args = p.parse_args()

    check_sex_libc()
    check_webkit_deps_script()
    check_no_fake_webkit_standin()
    check_ports_jsc()
    check_kaleidoscope_wiring(args.skip_cargo)
    print("[webkit.port.gate] PASS")


if __name__ == "__main__":
    main()
