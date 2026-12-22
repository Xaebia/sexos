# WebCore for SexOS: the port configures, the JIT is proven

Lane P6 (megawave 6, issue 1557). Branch `claude/project-thread-78amkp`, PR 1585.

## Proven (2026-12-22)
The JIT build of `jsc` (baseline and DFG, 58 MiB, key-bytes scan clean) passes the QEMU
gate: 6, 42, and a function run 200,000 times prints `19999900000 2` (two DFG compiles),
with every code page going through OPEN and SEAL (CI job 157872691281, commit ba0f0b11).

## Added now (not yet proven)
`ports/webkit`: a WebKit port named `SexOS` for stage 2, the page engine.

- `cmake/OptionsSexOS.cmake` and one `PlatformSexOS.cmake` per library: WTF,
  JavaScriptCore, PAL and WebCore as static libraries. No GLib, no WebKit2 process layer,
  no curl, no OpenGL. Drawing by cairo into memory, text by FreeType, HarfBuzz
  and Fontconfig, generic run loop, POSIX files and threads.
- `sexos_port.py` puts those files into a WebKit checkout and makes three edits to
  WebKit's own files (port name, `PLATFORM(SEXOS)`, no OpenGL link).
- `build_webcore.sh` and the workflow "WebCore for SexOS". With all packages replaced by
  empty stand-ins (look-ahead mode) the port configures: 6,489 build steps to `libWebCore.a`.

## Libraries
The toolchain lane added thirteen sysroot packages the same day (PR 1671, group
`webcore`): zlib, libpng, libjpeg-turbo, libwebp, FreeType, HarfBuzz with ICU, expat,
Fontconfig, libxml2, SQLite, pixman, cairo and OpenSSL's libcrypto. Web Crypto cannot be
switched off in WebKit 2.54, so libcrypto backs it and the hashes; TLS stays with the host.

## Next
Platform sources (`ports/webkit/platform`): fonts, screen, theme, pasteboard, network and
hashing through the host; then a first program that lays out and paints one page to a
picture under QEMU; then the view inside Kaleidoscope.
