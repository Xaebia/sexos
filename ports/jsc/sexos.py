#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""The SexOS changes to a WebKit checkout, as scripted edits. Run again safely.

  sexos.py WEBKIT_DIR [PORT_DIR]
"""
import shutil
import sys
from pathlib import Path


def edit(path, old, new, marker):
    if not path.is_file():
        return
    text = path.read_text()
    if marker in text:
        return
    if old not in text:
        sys.exit(f"{path}: expected text not found for the SexOS edit ({marker!r}); WebKit moved, update ports/jsc/sexos.py")
    path.write_text(text.replace(old, new, 1))
    print(f"[jsc.sexos] edited {path}")


def main():
    wk = Path(sys.argv[1])
    port_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent

    platform_cmake_dst = wk / "Source/cmake/PlatformSexOS.cmake"
    platform_cmake_src = port_dir / "PlatformSexOS.cmake"
    if platform_cmake_src.is_file():
        shutil.copy2(platform_cmake_src, platform_cmake_dst)
        print(f"[jsc.sexos] installed {platform_cmake_dst}")

    os_h = wk / "Source/WTF/wtf/PlatformOS.h"
    # OS(SEXOS), and SexOS counts as OS(UNIX): its C library is POSIX-shaped.
    edit(os_h, "/* OS(LINUX) - Linux */",
         "/* OS(SEXOS) - SexOS */\n#if defined(__sexos__)\n#define WTF_OS_SEXOS 1\n#endif\n\n/* OS(LINUX) - Linux */",
         "WTF_OS_SEXOS 1")
    edit(os_h, "    || OS(OPENBSD)          \\\n", "    || OS(OPENBSD)          \\\n    || OS(SEXOS)            \\\n", "|| OS(SEXOS)")

    # Disable signal-based thread suspension and WRPKRU on SexOS.
    use_h = wk / "Source/WTF/wtf/PlatformUse.h"
    edit(use_h, "#if OS(UNIX)\n#define USE_PTHREADS 1\n#endif\n",
         "#if OS(UNIX)\n#define USE_PTHREADS 1\n#endif\n\n#if OS(SEXOS)\n#define USE_PTHREAD_SIGNALS_FOR_SUSPENSION 0\n#endif\n",
         "USE_PTHREAD_SIGNALS_FOR_SUSPENSION 0")

    # CMake resets UNIX for a "Generic" system, so name SexOS in the OS switch and include PlatformSexOS.cmake.
    edit(wk / "Source/cmake/WebKitCommon.cmake",
         "    else ()\n        message(FATAL_ERROR \"Unknown OS",
         "    elseif (SEXOS)\n        set(WTF_OS_UNIX 1)\n        set(UNIX TRUE)\n        include(PlatformSexOS OPTIONAL)\n    else ()\n        message(FATAL_ERROR \"Unknown OS",
         "elseif (SEXOS)")

    # The generic footprint asks memoryStatus(), which WebKit has for Linux, FreeBSD and
    # iOS only. SexOS reports "not known" (0) until it reads its own program statistics.
    edit(wk / "Source/WTF/wtf/generic/MemoryFootprintGeneric.cpp",
         "    auto memoryUse = memoryStatus();\n    return memoryUse.memoryFootprint;\n",
         "#if OS(SEXOS)\n    return 0;\n#else\n    auto memoryUse = memoryStatus();\n    return memoryUse.memoryFootprint;\n#endif\n",
         "#if OS(SEXOS)\n    return 0;")


if __name__ == "__main__":
    main()
