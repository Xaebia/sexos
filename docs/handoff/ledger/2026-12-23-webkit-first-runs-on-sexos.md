# WebKit's page engine and Prism run on SexOS (QEMU)

Date: 2026-12-23. Branch `claude/project-thread-78amkp`, PR 1585. Follows
`2026-12-22-webkit-prism-host.md`.

## What ran

Commit e6fbef61, workflow "WebCore for SexOS", job "webshot and Prism run on SexOS (QEMU)":

- `webshot` (the engine with no window), every line it checks:
  `title=script 42 1`, `painted 320x120 ink=5987 red=1200`, `click title=clicked`,
  `typed title=typed hi`, `storage title=stored b 2 1 seeded=v writes=1`,
  `database title=db 42`, `list title=chose two`,
  `video title=video 64x48 2 playing green=3072 opened=1`. The JIT is on.
- `prism` (the Rust window): its test page, typed keys and F2, the toolbar's address
  field, a page from the gate's site over our network stack (style sheet, picture,
  script, cookie, synchronous request, fetch), and a second visit that asks the server
  for nothing it kept. Frames after the first take 6 to 14 ms.

Both programs are kept as whole files on the prerelease `programs-for-x17`
(`webshot-e6fbef610`, `prism-e6fbef610`) for a run on the x17; that run is not done yet.

## What stood in the way (in the order found)

1. The loader refused `webshot` (`reason=Relocation`): two references to an optional
   thread-local start-up hook were left for a run-time linker. `webshot` links with
   `--no-dynamic-linker`.
2. `RunLoop::initializeMain()` was called after `WTF::initializeMainThread()`, which
   already does it (a RELEASE_ASSERT).
3. `Page::setActivityState` before `LocalFrame::init`: the focus controller read the
   selection of a document that did not exist.
4. WebKit loads only the `about:` addresses it knows; a host's own `about:NAME` page is
   given to the engine as `about:blank#NAME`.
5. `PopupMenuSexOS::show` kept a font out of a temporary `PopupMenuStyle`.
6. A Rust program must run C constructors itself (`sex_libc::cxx::run_constructors`);
   without them pixman has no drawing routines.
7. A page given as text starts and ends loading in one engine turn; Prism only saw the end.
8. Bare WebCore leaves off what every browser turns on: local and session storage,
   automatic image loading, lazy loading, form validation, site quirks and more. They are
   set in `sexos_web_view_create`.
9. A page without a `PageIdentifier` has no media session manager: `play()` never starts.
10. Replies streamed to the engine were never stored in Prism's cache; the cache index
    was only written while loads were going.

## Tools added for this

- `ports/webkit/host/SexOSAbort.c`: programs holding the engine link with `--wrap=abort`;
  an abort prints `[web.abort] at=` and the unwound callers. `[std.abort] callers` is of
  no use in C++ code (no frame pointers).
- The gates name a fault: the `[crash.record]` address less the image base (from
  `[app.program.loaded] entry=`) through llvm-symbolizer, with the instructions around
  it. They stop waiting as soon as the program is refused, aborts or faults.
- `sexos_port.py` adds `RELEASE_ASSERT(m_fonts)` to `FontCascade::primaryFont`, so an
  unfilled font list is an abort with callers, not a bare null read.

## Still open

A real clip through FFmpeg in Prism (gate step added with this note, result pending),
Media Source, media controls, IndexedDB and Cache API kept on disk, the JIT's patches
of pointers into sealed code, concurrent JIT, Prism inside Kaleidoscope, the x17 run.

## Short files in the streaming player

`apps/streamtube/src/player.rs` (shared with Stream Tube) asks for a file's first two
512 KiB pieces at once. For a file shorter than one piece the second ask is answered 416
with `Content-Range: bytes */N`; that answer now tells the length for any stream, not
only a live one (it used to end playback with "Media server returned HTTP 416").

## Tabs in Prism

Each tab is an engine view of its own (`apps/prism/src/view.rs`, at most 24); the toolbar
page grew a tab strip (`bar.html`, `setTabs`, words `new`, `tab N`, `close N`). Keys:
Ctrl+T, Ctrl+W, Ctrl+Tab, Ctrl+Shift+Tab, Ctrl+1 to 9. A page asking for a new window gets
a new tab. The window closes with its last tab. Records: `[prism.tab] opened|closed`.
Tabs behind the front one keep running; nothing throttles them yet.

## A clip in a page: what stopped it

In order: a 28 KiB file answered 416 for its second piece (player now takes the length
from that answer); four tiled Prism windows left the page no room (the gate closes each
with Ctrl+W); WebKit plays a stream only once told there is enough, the player showed a
picture only once playing (an open, paused stream now reports enough); after the end the
player wrote its totals every turn (an ended stream rests); and the one that took longest:
`sex-media` sets sex-libc's clock on the first stream when the program set none
(`set_clock_default`: date 0, steady clock from ticks). In a sex-std program that replaces
the real clock, the steady clock jumps back, and every timer the engine had set never
fires: the page's script went silent the moment playback began. Prism sets the clock
itself first thing in `main`. Any other sex-std program that uses sex-media has the same trap.
