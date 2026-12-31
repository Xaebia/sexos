# WebKit port, stage 1: JavaScriptCore builds and links as a SexOS program

Date: 2026-12-18. Thread "Port WebKit into Kaleidoscope" (megawave 6 lane P6).

## What is here

- `ports/jsc/build_jsc.sh`: fetches WebKit `webkitglib/2.54` (only the folders the
  `JSCOnly` port needs), applies `ports/jsc/sexos.py`, configures with
  `sdk/cmake/sexos-toolchain.cmake` and builds the `jsc` shell. Interpreter only:
  no JIT, no WebAssembly, the system allocator.
- `ports/jsc/sexos.py`: the SexOS changes to WebKit as scripted edits (three so far:
  `OS(SEXOS)` in `PlatformOS.h` and in the `OS(UNIX)` list, SexOS in the CMake OS
  switch, and the generic memory footprint returning "not known").
- `.github/workflows/jsc.yml`: the build as a CI job, not part of the merge gate.

## State

- All 2,669 build steps pass and `jsc` links and passes `scripts/key_bytes.py`
  (run 50341894548). It needed three C library additions from the toolchain thread
  (PR 1553): the main task's stack bounds, `statvfs`, `tzname`.
- `jsc` has NOT run on SexOS yet. First run on the x17 is requested.

## Next

1. First `run jsc` (x17, then a QEMU gate).
2. Thread suspension for the collector without signals.
3. JIT over sealed code pages (W^X under PKU).
4. WebCore with a SexOS platform layer, drawn by Kaleidoscope's Rust host.
