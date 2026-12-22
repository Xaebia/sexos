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


def edit_all(path, old, new, marker, count):
    text = path.read_text()
    if marker in text:
        return
    if text.count(old) != count:
        sys.exit(f"{path}: expected {count} places for the SexOS edit ({marker!r}), found {text.count(old)}; WebKit moved, update ports/jsc/sexos.py")
    path.write_text(text.replace(old, new))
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
    if "--jit" in sys.argv[2:]:
        jit(wk)


def jit(wk):
    """The JIT on SexOS: a page is code or data, never both (sex_pdx::program_code).

    WebKit already has a mode that flips protection around every write into JIT memory
    (ENABLE_MPROTECT_RX_TO_RWX). SexOS uses it with its own call in place of mprotect:
    OPEN makes pages writable data, SEAL checks the bytes and makes them code. Only heap
    pages can become code, so the executable pool is one heap block, 64 MiB."""
    enable = wk / "Source/WTF/wtf/PlatformEnable.h"
    edit(enable, "#if !defined(ENABLE_MPROTECT_RX_TO_RWX)\n",
         "#if OS(SEXOS) && !defined(ENABLE_MPROTECT_RX_TO_RWX)\n#define ENABLE_MPROTECT_RX_TO_RWX 1\n#endif\n\n"
         "#if !defined(ENABLE_MPROTECT_RX_TO_RWX)\n",
         "#if OS(SEXOS) && !defined(ENABLE_MPROTECT_RX_TO_RWX)")
    # Assembly files: ELF directives and PLT calls as on Linux.
    asm = wk / "Source/WTF/wtf/InlineASM.h"
    edit(asm, "#if (OS(LINUX) || OS(FREEBSD) || OS(HAIKU) || OS(QNX)) && CPU(X86_64)",
         "#if (OS(LINUX) || OS(SEXOS) || OS(FREEBSD) || OS(HAIKU) || OS(QNX)) && CPU(X86_64)",
         "#if (OS(LINUX) || OS(SEXOS) || OS(FREEBSD)")
    edit_all(asm, "#elif  OS(LINUX)               \\\n", "#elif  OS(LINUX) || OS(SEXOS)  \\\n", "#elif  OS(LINUX) || OS(SEXOS)  \\\n", 2)
    # The executable pool comes from the heap (the only pages SEAL accepts), without
    # guard pages. It starts as zeroed data.
    edit(wk / "Source/WTF/wtf/posix/OSAllocatorPOSIX.cpp",
         "    // All POSIX reservations start out logically committed.\n",
         "#if OS(SEXOS)\n    if (executable) {\n"
         "        UNUSED_PARAM(usage); UNUSED_PARAM(address); UNUSED_PARAM(writable); UNUSED_PARAM(jitCageEnabled);\n"
         "        UNUSED_PARAM(numGuardPagesToAddOnEachEnd); UNUSED_PARAM(uncommitted);\n"
         "        void* sexosCode = nullptr;\n        if (posix_memalign(&sexosCode, pageSize(), bytes))\n            return nullptr;\n"
         "        WTF_ALLOW_UNSAFE_BUFFER_USAGE_BEGIN\n        memset(sexosCode, 0, bytes);\n        WTF_ALLOW_UNSAFE_BUFFER_USAGE_END\n"
         "        return sexosCode;\n    }\n#endif\n"
         "    // All POSIX reservations start out logically committed.\n",
         "void* sexosCode")
    alloc = wk / "Source/JavaScriptCore/jit/ExecutableAllocator.cpp"
    edit(alloc, "#if defined(FIXED_EXECUTABLE_MEMORY_POOL_SIZE_IN_MB) && FIXED_EXECUTABLE_MEMORY_POOL_SIZE_IN_MB > 0\n",
         "#if OS(SEXOS) && !defined(FIXED_EXECUTABLE_MEMORY_POOL_SIZE_IN_MB)\n#define FIXED_EXECUTABLE_MEMORY_POOL_SIZE_IN_MB 64\n#endif\n\n"
         "#if OS(SEXOS) && ENABLE(JIT)\n"
         "// SYS_PROGRAM_CODE (82): rdi = 1 SEAL or 2 OPEN, rsi = first page, rdx = pages (256 a call at most).\n"
         "// Status 0 done, 2 try again, 7 the bytes hold an instruction code may not contain (rsi = its offset).\n"
         "static int sexosProtect(void* start, size_t bytes, int protection)\n{\n"
         "    uint64_t op = (protection & 2) ? 2 : 1; // PROT_WRITE\n"
         "    uintptr_t at = reinterpret_cast<uintptr_t>(start);\n"
         "    for (size_t pages = bytes / 4096; pages;) {\n"
         "        uint64_t count = pages > 256 ? 256 : pages;\n"
         "        uint64_t status = 82, first = op, second = at, third = count;\n"
         "        __asm__ volatile(\"syscall\" : \"+a\"(status), \"+D\"(first), \"+S\"(second), \"+d\"(third) : : \"rcx\", \"r11\", \"r8\", \"r10\", \"memory\");\n"
         "        if (status == 2) {\n            Thread::yield();\n            continue;\n        }\n"
         "        if (status) {\n"
         "            dataLogLn(\"SexOS refused JIT pages: \", op == 1 ? \"seal\" : \"open\", \" at \", RawPointer(reinterpret_cast<void*>(at)), \" pages \", count, \" status \", status, \" offset \", second);\n"
         "            CRASH();\n        }\n"
         "        at += count * 4096;\n        pages -= count;\n    }\n    return 0;\n}\n"
         "#define JSC_PROTECT_JIT_PAGES sexosProtect\n#else\n#define JSC_PROTECT_JIT_PAGES mprotect\n#endif\n\n"
         "#if defined(FIXED_EXECUTABLE_MEMORY_POOL_SIZE_IN_MB) && FIXED_EXECUTABLE_MEMORY_POOL_SIZE_IN_MB > 0\n",
         "JSC_PROTECT_JIT_PAGES")
    edit_all(alloc, "                    mprotect(startAddress + pageSize * first", "                    JSC_PROTECT_JIT_PAGES(startAddress + pageSize * first", "JSC_PROTECT_JIT_PAGES(startAddress + pageSize * firstFirst", 2)
    edit_all(alloc, "                mprotect(startAddress + pageSize * first", "                JSC_PROTECT_JIT_PAGES(startAddress + pageSize * first", "            if (firstLastWriterPage != -1)\n                JSC_PROTECT_JIT_PAGES", 2)
    # With the JIT on and WebAssembly off nothing else brings this header in first.
    edit(wk / "Source/JavaScriptCore/bytecode/InlineCacheCompiler.h",
         "#include \"AccessCase.h\"\n", "#include \"AccessCase.h\"\n#include \"CCallHelpers.h\"\n", "#include \"CCallHelpers.h\"")
    edit(wk / "Source/JavaScriptCore/runtime/ScriptExecutable.cpp",
         "#include \"CodeBlock.h\"\n", "#include \"CodeBlock.h\"\n#include \"CompilationResult.h\"\n", "#include \"CompilationResult.h\"")
    # One thread writes code for now: a page that is open for writing is not executable,
    # so a compiler thread must not open a page the JavaScript thread is running in.
    edit(wk / "Source/JavaScriptCore/runtime/Options.cpp",
         "#if !ENABLE(SIGNAL_BASED_VM_TRAPS)\n    Options::usePollingTraps() = true;\n#endif\n",
         "#if !ENABLE(SIGNAL_BASED_VM_TRAPS)\n    Options::usePollingTraps() = true;\n#endif\n\n"
         "#if OS(SEXOS)\n    Options::useConcurrentJIT() = false;\n#endif\n",
         "#if OS(SEXOS)\n    Options::useConcurrentJIT() = false;")

if __name__ == "__main__":
    main()
