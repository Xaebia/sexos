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
    # UNTIL SexOS HAS RESERVE-ONLY MAPPINGS (pages on first touch): its mmap commits
    # and clears every page at once and cannot give back part of a mapping, so the
    # two edits below keep JavaScriptCore from asking for gigabytes at start. Remove
    # both when sex-libc's reservation allocator lands (toolchain thread + kernel).
    # 1. An aligned reservation is one aligned block instead of "map twice the size,
    #    give back both ends".
    edit(wk / "Source/WTF/wtf/posix/OSAllocatorPOSIX.cpp",
         "    // Add the alignment so we can ensure enough mapped memory to get an aligned start.\n",
         "#if OS(SEXOS)\n    UNUSED_PARAM(usage); UNUSED_PARAM(address); UNUSED_PARAM(writable); UNUSED_PARAM(executable);\n"
         "    UNUSED_PARAM(jitCageEnabled); UNUSED_PARAM(numGuardPagesToAddOnEachEnd);\n"
         "    void* sexosAligned = nullptr;\n    if (posix_memalign(&sexosAligned, alignment, bytes))\n        return nullptr;\n"
         "    WTF_ALLOW_UNSAFE_BUFFER_USAGE_BEGIN\n    memset(sexosAligned, 0, bytes);\n    WTF_ALLOW_UNSAFE_BUFFER_USAGE_END\n    return sexosAligned;\n#endif\n"
         "    // Add the alignment so we can ensure enough mapped memory to get an aligned start.\n",
         "void* sexosAligned")
    # 2. The structure heap is 64 MiB instead of 4 GiB of address space.
    edit(wk / "Source/JavaScriptCore/heap/StructureAlignedMemoryAllocator.cpp",
         "        RELEASE_ASSERT(hasOneBitSet(preferredStructureHeapSize));\n",
         "#if OS(SEXOS)\n        if (!Options::structureHeapSizeInKB())\n            preferredStructureHeapSize = 64 * MB;\n#endif\n"
         "        RELEASE_ASSERT(hasOneBitSet(preferredStructureHeapSize));\n",
         "preferredStructureHeapSize = 64 * MB")


if __name__ == "__main__":
    main()
