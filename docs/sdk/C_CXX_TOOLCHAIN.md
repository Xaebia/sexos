# The shared C and C++ toolchain (sysroot)

One sysroot builds every C and C++ port that runs as a SexOS program: WebKit, Mesa,
ICU, CPython, SDL games, DXVK. Port threads use it as is and send missing C library
functions to its owner (mega wave lane L05) instead of patching `sex-libc` on their
own. C++ stays outside the core system: each port is a sandboxed program
(docs/DESIGN_GUARDRAILS.md section 7). Nothing here touches the kernel.

## Build it

```sh
# Linux (CI runners, cloud boxes): clang 20 + LLVM tools 20, musl headers
sudo apt install clang-20 lld-20 llvm-20 musl-dev cmake ninja-build meson pkgconf
# macOS: brew install llvm   (Homebrew's clang is found on its own)

bash scripts/build_sysroot.sh                      # about 2 min after libc++ is built
SEXOS_SYSROOT_PACKAGES="icu webcore" bash scripts/build_sysroot.sh   # with optional packages (needs gperf, tclsh, perl, meson)
```

| What | Where |
|---|---|
| Compiler choice | `scripts/sexos_clang.sh`: `SEXOS_CLANG`/`SEXOS_CLANGXX`, default newest clang-21/20/19 on PATH, then Homebrew llvm. Clang 19 or newer is required (libc++ 20 headers). |
| libc++ 20 (libc++, libc++abi with libunwind) | `scripts/build_libcxx.sh` -> `target/libcxx` (`LLVM_TAG`, default `llvmorg-20.1.8`; `SEXOS_LIBCXX` = install folder). `target/libcxx/bin/clang(++)` link to the compilers that built it. |
| Sysroot | `scripts/build_sysroot.sh` -> `target/sexos-sysroot` (`SEXOS_SYSROOT` to move it) |
| C and C++ compilers | `<sysroot>/bin/x86_64-sexos-clang`, `x86_64-sexos-clang++` (the clang that built libc++ is written in) |
| Linker driver | `<sysroot>/bin/x86_64-sexos-ld` (ld.lld; static PIE; loader-clean code) |
| Binary tools | `<sysroot>/bin/x86_64-sexos-{ar,ranlib,nm,objcopy,strip}` (LLVM of the same release) |
| pkg-config | `<sysroot>/bin/x86_64-sexos-pkg-config` (only `.pc` files in the sysroot, `--static`) |
| CMake | `-DCMAKE_TOOLCHAIN_FILE=sdk/cmake/sexos-toolchain.cmake` (`SEXOS` is true in CMake) |
| Meson | `--cross-file <sysroot>/meson-cross.ini` (template `sdk/meson/sexos-cross.ini`; `host_machine.system() == 'sexos'`) |
| Autotools | `--host=x86_64-unknown-linux-gnu CC=<sysroot>/bin/x86_64-sexos-clang CXX=...clang++ AR=...-ar` |
| Packages | `scripts/sysroot_packages/<name>.sh SYSROOT` installs headers, `.a`, `.pc` and CMake package files into the sysroot. ICU 74.2; group `webcore` = zlib 1.3.1, libpng 1.6.44, libjpeg-turbo 3.0.4, libwebp 1.4.0 (demux, mux), FreeType 2.13.3, HarfBuzz 10.1.0 (+ harfbuzz-icu), expat 2.6.4, fontconfig 2.15.0, libxml2 2.13.5, SQLite 3.47.2, pixman 0.42.2, cairo 1.18.0 (image + FreeType only), OpenSSL 3.5.4 (libcrypto only). Proof: sdk/cmake/packages-smoke |
| What libc lacks | `<sysroot>/lib/sexos-libc-missing.txt`; the headers mark each missing function unavailable, so a call fails at compile time with its name |

In C and C++ code `__sexos__` is defined. Programs are single static PIE images: no
shared libraries, `dlopen` only for the std target's own `.so` rules. The code model
is SSE2 without AVX and without a red zone (the program target's rules); a port that
wants AVX uses run-time dispatch with target attributes.

## C inside Rust programs (cc-rs, -sys crates)

A Rust program built for `x86_64-sex-std.json` whose dependencies compile C or C++
through the `cc` crate (libgit2-sys, lua-src, tree-sitter grammars, ...) needs no
per-crate setup: `.cargo/config.toml` sets `CC_x86_64_sex_std`, `CXX_x86_64_sex_std`,
`AR_x86_64_sex_std` (and `CFLAGS`/`CXXFLAGS_x86_64_sex_std = -O2`) to the wrappers in
`sdk/cc/`.

* With the sysroot built (or `SEXOS_SYSROOT` set) they are the sysroot's compilers, so
  a missing libc function is a compile-time error naming sex-libc. Without it, C still
  compiles against plain musl headers (`musl-dev` / `MUSL_INCLUDE`); C++ needs the
  sysroot. The `--target` cc-rs derives (`x86_64-unknown-hermit`) is dropped.
* C++ links with no extra flags: the C++ wrapper leaves `libc++.a` in the build
  script's `OUT_DIR` (a linker script for the sysroot's libc++ and libc++abi), so
  cc-rs's `-lc++` resolves.
* The program links the C library itself: depend on `sex-std` and `sex-libc` and write
  `use sex_std as _; use sex_libc as _;` in `main.rs` (as apps/chello does).
* Proof: `sdk/cc/smoke` (plain `cc::Build`, C and C++), built in `.github/workflows/sysroot.yml`.

## Memory: mmap, munmap, madvise

Anonymous `mmap` hands out first-touch address space from the kernel's RESERVE call
(`sex_pdx::program_memory`, SYS_PROGRAM_MEMORY 81), through `crates/sex-libc/src/vmspace.rs`.
Reserving gigabytes costs nothing; a page gets a zeroed frame when it is first touched.
`munmap` of any page-aligned part, and `madvise(MADV_DONTNEED|MADV_FREE)`, give the frames
back (DECOMMIT); the range reads zero when touched again. `MAP_FIXED` works inside that
space. Limits: `mprotect` is accepted and changes nothing (no PROT_NONE guards yet);
reserved memory is not swapped by Denim and cannot be pinned for DMA or the GPU, so
memory a driver pins (NVK buffers) must come from the heap (`malloc`), not `mmap`. File
mappings are still copies read into heap memory, whole mappings only. On a kernel without
RESERVE, anonymous mappings fall back to zeroed heap memory.

## Rules for port threads

* Never copy headers or libraries next to the sysroot: `CMAKE_SYSROOT` hides every
  other prefix. Put them in with a `scripts/sysroot_packages/<name>.sh` script.
* A missing function: check `sexos-libc-missing.txt`, then ask the L05 thread (or send
  a PR touching only `crates/sex-libc`). No `#define` stubs in port patch sets.
* `pthread`: mutexes, condition variables, rwlocks, once, keys, barriers, spinlocks and
  semaphores are real (program workers). Signals are never delivered: `sigaction` and
  the masks are recorded and do nothing, as on WASI.
* The CI cache key of the sysroot is the hash of the scripts above and `crates/sex-libc`.

## Adding a sysroot package

Copy one of `scripts/sysroot_packages/*.sh`: set NAME, VERSION, URL (a pinned tarball on
an official host) and SHA256, write `build()` with `pkg_cmake`, `pkg_meson` or
`pkg_configure` from `common.sh`, and end with `pkg_run build`. Builds install under
`/usr`, which `pkg_install` folds into the sysroot's top `include/` and `lib/`, rewriting
`.pc` files to an empty prefix. The CMake toolchain sets `UNIX` again after every
`project()` (`sdk/cmake/sexos-project.cmake`), so projects take their POSIX naming.
