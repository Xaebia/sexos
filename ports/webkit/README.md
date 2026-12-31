# WebKit for SexOS (WebKit port, stage 2: WebCore)

Stage 2 of the WebKit port into Kaleidoscope. Stage 1 (`ports/jsc`) runs WebKit's
JavaScript engine on SexOS, with its JIT. This stage builds the page engine, WebCore, as a
new WebKit port named `SexOS`, and gives it the pieces of a platform it asks for.

    bash ports/webkit/build_webcore.sh     # needs the sysroot with ICU and the libraries below

## Shape

- One static engine inside Kaleidoscope's Rust host: WTF, JavaScriptCore, PAL and WebCore
  as static libraries, no second process, no GLib, no WebKit2 layer. SexOS already keeps
  programs apart, and Kaleidoscope's own page lanes are the place for a tab's isolation.
- Drawing is cairo's image surface into memory the host lends. Text is FreeType, HarfBuzz
  and Fontconfig. WebKit gets no compositor of its own and no OpenGL.
- The window, input, network, storage, hashing and media come from the host, through a
  small C interface (`ports/webkit/host/sexos_web.h`; network and cookies through
  `platform/network/SexOSNetwork.h`, clipboard and screen through `platform/SexOSPlatform.h`).
  No curl. OpenSSL's libcrypto only for Web Crypto and hashes; TLS is the host's.
- Run loop, threads and files are WTF's generic and POSIX ones on sex-libc.

## Files

- `cmake/` the port's CMake files. `sexos_port.py` copies them to where WebKit looks
  (`Source/cmake/OptionsSexOS.cmake`, and `PlatformSexOS.cmake` of each library).
- `platform/` the port's own sources, copied to `Source/WebCore/platform/sexos`.
- `sexos_port.py` also makes the few edits to WebKit's own files (the port's name,
  `PLATFORM(SEXOS)`, no OpenGL link). `ports/jsc/sexos.py` runs first: its edits are shared.

- `host/` the embedder: `libsexosweb` (page, frame loader, chrome and editor clients,
  fonts from memory, the C interface), `webshot` (a page parsed, scripted, laid out,
  painted, clicked and typed into with no window: `scripts/webshot_gate.py`), and
  `libsexosengine.a`, the whole engine as one archive for a host CMake does not link.

## Prism

`apps/prism` is the Rust host: a SexOS window (sex-std), keys and pointer turned into
what the web calls them, the desktop's fonts handed over from memory, WebKit's pixels
shown through the window. Its toolbar (back, forward, reload, address field) is a page
of its own in a second view (`apps/prism/src/bar.html`). `scripts/build_prism.sh` builds it against the engine;
`scripts/prism_gate.py` runs `run prism about:check` under QEMU. It is its own workspace
and not in the image yet. Prism is a working name for the piece that becomes
Kaleidoscope's page engine. Its network (`apps/prism/src/net.rs`) is SexOS's own: one
`sex_app::net::Exchange` per request, polled from the window's loop, with Kaleidoscope's
cookie jar (`sex_fetch::Jar`); start it with `run +net prism ADDRESS`.

## Libraries from the sysroot

zlib, libpng, libjpeg-turbo, libwebp, FreeType, HarfBuzz (with ICU), Fontconfig (and
expat), libxml2, SQLite, pixman, cairo, OpenSSL's libcrypto, and ICU
(`SEXOS_SYSROOT_PACKAGES="icu webcore"`). They are sysroot packages
(`scripts/sysroot_packages`), owned by the toolchain lane. Configuring stops with one
`[webcore.packages] missing from the sysroot:` line that names all that are absent.

A missing C library function is reported to the toolchain thread (lane L05), never
stubbed here.

## Not yet

Media (video, audio, Media Source), WebGL, WebAssembly, the FTL JIT and the remote
inspector are off in `cmake/OptionsSexOS.cmake`, each until its piece of the host exists.
