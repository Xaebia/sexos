#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""The SexOS changes to a WebKit checkout, as scripted edits. Run again safely.

  sexos.py WEBKIT_DIR
"""
import sys
from pathlib import Path


def edit(path, old, new, marker):
    text = path.read_text()
    if marker in text:
        return
    if old not in text:
        sys.exit(f"{path}: expected text not found for the SexOS edit ({marker!r}); WebKit moved, update ports/jsc/sexos.py")
    path.write_text(text.replace(old, new, 1))
    print(f"[jsc.sexos] edited {path}")


def main():
    wk = Path(sys.argv[1])
    os_h = wk / "Source/WTF/wtf/PlatformOS.h"
    # OS(SEXOS), and SexOS counts as OS(UNIX): its C library is POSIX-shaped.
    edit(os_h, "/* OS(LINUX) - Linux */",
         "/* OS(SEXOS) - SexOS */\n#if defined(__sexos__)\n#define WTF_OS_SEXOS 1\n#endif\n\n/* OS(LINUX) - Linux */",
         "WTF_OS_SEXOS 1")
    edit(os_h, "    || OS(OPENBSD)          \\\n", "    || OS(OPENBSD)          \\\n    || OS(SEXOS)            \\\n", "|| OS(SEXOS)")
    # CMake resets UNIX for a "Generic" system, so name SexOS in the OS switch.
    edit(wk / "Source/cmake/WebKitCommon.cmake",
         "    else ()\n        message(FATAL_ERROR \"Unknown OS",
         "    elseif (SEXOS)\n        set(WTF_OS_UNIX 1)\n        set(UNIX TRUE)\n    else ()\n        message(FATAL_ERROR \"Unknown OS",
         "elseif (SEXOS)")
    # The generic footprint asks memoryStatus(), which WebKit has for Linux, FreeBSD and
    # iOS only. SexOS reports "not known" (0) until it reads its own program statistics.
    edit(wk / "Source/WTF/wtf/generic/MemoryFootprintGeneric.cpp",
         "    auto memoryUse = memoryStatus();\n    return memoryUse.memoryFootprint;\n",
         "#if OS(SEXOS)\n    return 0;\n#else\n    auto memoryUse = memoryStatus();\n    return memoryUse.memoryFootprint;\n#endif\n",
         "#if OS(SEXOS)\n    return 0;")
    # Random numbers come from getentropy(): SexOS has no /dev/urandom to open.
    edit(wk / "Source/WTF/wtf/RandomDevice.cpp",
         "    int ret = 0;\n    do {\n        ret = open(\"/dev/urandom\", O_RDONLY, 0);\n",
         "#if OS(SEXOS)\n    m_fd = -1;\n    return;\n#endif\n"
         "    int ret = 0;\n    do {\n        ret = open(\"/dev/urandom\", O_RDONLY, 0);\n",
         "m_fd = -1;\n    return;")
    edit(wk / "Source/WTF/wtf/RandomDevice.cpp",
         "#elif OS(UNIX)\n    ssize_t amountRead = 0;\n",
         "#elif OS(SEXOS)\n    for (size_t done = 0; done < buffer.size();) {\n"
         "        size_t count = buffer.size() - done > 256 ? 256 : buffer.size() - done;\n"
         "        RELEASE_ASSERT(!getentropy(buffer.subspan(done).data(), count));\n"
         "        done += count;\n    }\n"
         "#elif OS(UNIX)\n    ssize_t amountRead = 0;\n",
         "#elif OS(SEXOS)\n    for (size_t done")

if __name__ == "__main__":
    main()
