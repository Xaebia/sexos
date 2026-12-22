# WebKit port: page clients, the C interface, and Prism (the Rust window around it)

Date: 2026-12-22. Lane: megawave 6 P6 (issue 1557). Branch `claude/project-thread-78amkp`, PR 1585.

## What changed

- `ports/webkit/host`: real page clients instead of WebKit's empty ones (frame loader,
  chrome, editor), back/forward list, loading by address or from a string, mouse, wheel
  and key input, focus, a host table for title, address, progress, failure, cursor,
  hovered link, new window, download, console, alert and confirm. All of it behind
  `sexos_web.h`, plain C.
- `libsexosengine.a`: the engine as one archive. WebKit keeps parts of WebCore and
  JavaScriptCore as loose object sets that only its own CMake link picks up.
- `apps/prism`: a Rust program on sex-std that owns the window and drives the engine:
  events in, pixels out, fonts from `sex-font` by memory, 8 ms pump. Own workspace, not in
  the image. `scripts/build_prism.sh`, gate `scripts/prism_gate.py`.
- `webshot` now also clicks a button and types into a field; its gate wants both.
- CI: the WebCore workflow builds Prism and runs both gates; after a pass the programs are
  kept on `vendor/webkit-programs-<commit>` (and jsc on `vendor/jsc-<engine>-programs-<commit>`)
  in 15 MiB parts with SHA256SUMS, because the x17 is fed from git and cannot fetch CI
  artifacts (`scripts/ci/publish_programs.sh`).

## Checked

- Local: `webshot` and `prism` link for SexOS and pass `scripts/key_bytes.py`.
- Not yet run anywhere when this was written: both gates run on CI under QEMU.

## Known gaps

- Prism's network host (`apps/prism/src/net.rs`: sex_app::net::Exchange per request,
  sex_fetch::Jar for cookies) is written and links; no page has been loaded over it yet.
  Bodies that are chunked or compressed arrive whole, not as they come. Cookies are not
  saved between runs. No cache.
- `<select>` pop-ups are not drawn; storage (local storage, IndexedDB, cache) is the
  empty provider; public suffix matching is a rule of thumb, not the list.
- Media, WebGL, WebAssembly, FTL stay off.
