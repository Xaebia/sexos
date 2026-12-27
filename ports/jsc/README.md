# JavaScriptCore for SexOS (WebKit port, stage 1)

Stage 1 of the WebKit port into Kaleidoscope: WebKit's JavaScript engine built as a
SexOS program, `jsc`, from WebKit's own sources. Interpreter first (no JIT), then the
JIT over sealed code pages.

    bash ports/jsc/build_jsc.sh            # needs the sysroot with ICU

`build_jsc.sh` fetches a pinned WebKit stable branch (only the folders JavaScriptCore
needs), applies `sexos.py` (the SexOS changes to WebKit, kept as small scripted edits
so they survive branch updates), configures the `JSCOnly` port with the SexOS CMake
toolchain and builds `jsc`. The build is long: it runs in `.github/workflows/jsc.yml`,
which keeps the full log and a list of distinct errors as artifacts.

A missing C library function is reported to the toolchain thread (lane L05), never
stubbed here.
