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

## Storage (same day)

- `ports/webkit/host/SexOSStorage.cpp`: localStorage and sessionStorage inside the engine
  (one shared area per origin, storage events to the other windows, 10 MB an origin);
  local storage read from and handed back to the host (`sexos_web_set_storage`).
- `apps/prism/src/keep.rs`: Prism keeps that and its cookies in Files under `Prism/`;
  a run without Files keeps them in memory and logs `[prism.keep] files=0`.
- webshot checks storage through a host (`storage title=stored b 2 1 seeded=v writes=N`).

## Clipboard, Public Suffix List, refused bytes (same day)

- `SexOSPlatformHost` gains `public_suffix`: the engine asks the host's Public Suffix
  List (Prism: the `psl` crate) instead of its rule of thumb. Prism also gives the engine
  the desktop's clipboard (plain text) and a screen size (`apps/prism/src/desk.rs`).
- `scripts/key_bytes_fix.py`: in 60 MiB of code three or four call distances hold
  WRPKRU or XRSTOR bytes by chance in ANY link order, so relinking with shuffled sections
  rarely ends (about 1 layout in 40 is clean). The fixer sends each such call or jump by
  way of a five-byte jump in a block the program sets aside (`sexos_key_stubs`), then
  `key_bytes.py` decides as before. Used for Prism and webshot.

## Toolbar (same day)

- Prism has a toolbar: back, forward, reload or stop, an address field with a progress
  line. It is a page of Prism's own in a second engine view on top of the window; it
  speaks to the window through its console (`prism:go ...`) and the window answers
  through `sexos_web_view_run_script` (new in `sexos_web.h`). Ctrl+L or F6 goes to the
  field; a typed host name gets https, anything else is searched for.

## Drop-down lists and the JIT (same day)

- `ports/webkit/host/SexOSPopupMenu.cpp`: the list a `<select>` opens is drawn by the
  view over the page (one surface, no windows of the engine's own) and takes the pointer
  and keys while open.
- `ports/jsc/sexos.py --jit`: generated code is scanned before it goes into the
  executable pool; a compile whose bytes the system would refuse is given up like one
  that ran out of executable memory (`[jsc.code.refused]`), and a call or jump distance
  written at link time goes by way of a jump elsewhere when it would hold them
  (`[jsc.code.rerouted]`). Before this a refused seal stopped the program. Still open:
  a pointer or 32-bit constant patched into sealed code later (not seen yet).

## Checked

- Local: `webshot` and `prism` link for SexOS and pass `scripts/key_bytes.py`.
- Not yet run anywhere when this was written: both gates run on CI under QEMU.

## Known gaps

- Prism's network host (`apps/prism/src/net.rs`: sex_app::net::Exchange per request,
  sex_fetch::Jar for cookies) is written and links; no page has been loaded over it yet.
  Bodies that are chunked or compressed arrive whole, not as they come. No cache.
- IndexedDB works through WebKit's own in-process server (`InProcessIDBServer`, built
  from the WebKit tree) but keeps its databases in memory; the Cache API is still the
  empty provider. Search fields keep no list of recent searches.
- Media, WebGL, WebAssembly, FTL stay off.

## Programs over the store's size (same day)

The first QEMU run of `webshot` stopped before boot: the program is 112 MiB stripped and
the disk program store holds 63 MiB (64 MiB a program). `scripts/big_program.py` strips a
gate's program and, when it still does not fit, serves it to the guest, which saves it as
`/bin/NAME` with Spindle's `fetch`; `run NAME` looks there first. Both gates use it.

## Page cache (same day)

`apps/prism/src/cache.rs`: an HTTP cache kept in Files under `Prism/cache/` (one file an
answer, `index.tsv`). GET answers with status 200 are fresh for what the server said
(`max-age`, `Expires`, or a tenth of the age since `Last-Modified`), then asked about with
`If-None-Match` / `If-Modified-Since`; a 304 renews the kept copy. Limits: 8 MiB an answer,
192 MiB and 4096 answers in all, the longest unused go first. The rules are checked on the
host; the gate visits its site twice and counts what the server was asked.

## Video and sound (same day)

- `ports/webkit/host/SexOSMedia.cpp`: WebKit's media player for this port decodes nothing.
  It asks a host table (`sexos_web_set_media`: open, play, seek, volume, rate, state,
  frame) sixty times a second while a stream is open and tells WebCore what changed; the
  picture is fetched when the page paints. It registers through
  `MediaPlayerFactorySupport`, so WebCore's own files only gain an enum name (`SexOS`,
  added by `sexos_port.py`). `WEBCORE_VIDEO=0` builds without it; with video on, the whole
  engine compiled and linked for SexOS without further port work.
- `apps/prism/src/media.rs`: that host on Stream Tube's streaming player
  (`apps/streamtube/src/player.rs`, `pipeline.rs`, `redirect.rs`, taken in by path, not
  copied): range pieces ahead of the decoder, sex-media's FFmpeg in the program, sound to
  the sound ring. Prism moved to the 2024 edition for it.
- Checked: `webshot` has a stream served by a stand-in decoder (size, length, play,
  64x48 green pixels painted). Not checked yet: a real file through FFmpeg in Prism.
- Not there: Media Source (what YouTube's own player needs), media controls drawn by the
  engine, codec strings weighed in `canPlayType`, buffered ranges (reported as "up to
  where it plays").
