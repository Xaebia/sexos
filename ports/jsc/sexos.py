#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""The SexOS changes to a WebKit checkout, as scripted edits. Run again safely.

  sexos.py WEBKIT_DIR [PORT_DIR] [--jit]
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
        sys.exit(f"{path}: place for the SexOS edit not found ({marker!r}); WebKit moved, update ports/jsc/sexos.py")
    path.write_text(text.replace(old, new, 1))
    print(f"[jsc.sexos] edited {path}")


def edit_all(path, old, new, marker, count):
    if not path.is_file():
        return
    text = path.read_text()
    if marker in text:
        return
    if text.count(old) != count:
        sys.exit(f"{path}: expected {count} places for the SexOS edit ({marker!r}), found {text.count(old)}; WebKit moved, update ports/jsc/sexos.py")
    path.write_text(text.replace(old, new))
    print(f"[jsc.sexos] edited {path}")


def main():
    wk = Path(sys.argv[1])
    port_arg = next((a for a in sys.argv[2:] if not a.startswith("-")), None)
    port_dir = Path(port_arg) if port_arg else Path(__file__).resolve().parent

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
    # Generated code must not hold the bytes the system refuses in code pages (WRPKRU,
    # XRSTOR: sex_pdx::program_code). A constant or a distance holds them by chance about
    # once in a hundred thousand instructions, which a long browsing session reaches.
    #  - Code as it leaves the assembler is scanned before it is copied in: a hit gives
    #    the compile up the way running out of executable memory does, and the function
    #    stays in the tier it was in.
    #  - A 32-bit distance written later (linking and relinking calls and jumps) goes by
    #    way of a jump placed elsewhere when the distance itself would hold them.
    edit(wk / "Source/JavaScriptCore/jit/ExecutableAllocator.h",
         "JS_EXPORT_PRIVATE void dumpJITMemory(const void*, const void*, size_t);\n",
         "JS_EXPORT_PRIVATE void dumpJITMemory(const void*, const void*, size_t);\n\n"
         "#if OS(SEXOS)\n"
         "// SexOS refuses a code page that holds WRPKRU (0F 01 EF), XRSTOR (0F AE /5, memory form) or\n"
         "// XRSTORS (0F C7 /3, memory form) at any offset.\n"
         "JS_EXPORT_PRIVATE bool sexosRefusesBytes(const uint8_t*, size_t);\n"
         "// Whether `bytes`, once at `destination` in the executable pool, would make such a place,\n"
         "// also together with the two bytes on either side that are there now.\n"
         "JS_EXPORT_PRIVATE bool sexosRefusesCode(void* destination, const void* bytes, size_t);\n"
         "// What to aim the 32-bit distance that ends at `from` at, to reach `to`: `to` itself, or a\n"
         "// jump to it placed elsewhere when the plain distance would hold refused bytes.\n"
         "JS_EXPORT_PRIVATE void* sexosRel32Target(void* from, void* to);\n"
         "#endif\n",
         "sexosRel32Target")
    edit(alloc, "#endif // ENABLE(LIBPAS_JIT_HEAP) && ENABLE(JIT)\n\n} // namespace JSC\n",
         "#endif // ENABLE(LIBPAS_JIT_HEAP) && ENABLE(JIT)\n\n"
         "#if OS(SEXOS)\n"
         "bool sexosRefusesBytes(const uint8_t* bytes, size_t size)\n{\n"
         "    WTF_ALLOW_UNSAFE_BUFFER_USAGE_BEGIN\n"
         "    for (size_t i = 0; i + 2 < size; ++i) {\n"
         "        if (bytes[i] != 0x0F)\n            continue;\n"
         "        uint8_t second = bytes[i + 1], third = bytes[i + 2];\n"
         "        unsigned reg = (third >> 3) & 7;\n        bool memory = (third >> 6) != 3;\n"
         "        if ((second == 0x01 && third == 0xEF) || (second == 0xAE && reg == 5 && memory) || (second == 0xC7 && reg == 3 && memory))\n"
         "            return true;\n    }\n"
         "    WTF_ALLOW_UNSAFE_BUFFER_USAGE_END\n"
         "    return false;\n}\n\n"
         "// The seam: two bytes that are in the pool now, then the first two of the new bytes (or\n"
         "// the last two of the new bytes, then two that are in the pool now).\n"
         "static bool sexosRefusesSeam(const uint8_t* first, const uint8_t* second)\n{\n"
         "    WTF_ALLOW_UNSAFE_BUFFER_USAGE_BEGIN\n"
         "    uint8_t seam[4] = { first[0], first[1], second[0], second[1] };\n"
         "    WTF_ALLOW_UNSAFE_BUFFER_USAGE_END\n"
         "    return sexosRefusesBytes(seam, 4);\n}\n\n"
         "bool sexosRefusesCode(void* destination, const void* source, size_t size)\n{\n"
         "    auto* bytes = static_cast<const uint8_t*>(source);\n"
         "    auto* at = static_cast<uint8_t*>(destination);\n"
         "    if (sexosRefusesBytes(bytes, size))\n        return true;\n"
         "    if (size < 2 || !isJITPC(at))\n        return false;\n"
         "    WTF_ALLOW_UNSAFE_BUFFER_USAGE_BEGIN\n"
         "    if (isJITPC(at - 2) && sexosRefusesSeam(at - 2, bytes))\n        return true;\n"
         "    if (isJITPC(at + size + 1) && sexosRefusesSeam(bytes + size - 2, at + size))\n        return true;\n"
         "    WTF_ALLOW_UNSAFE_BUFFER_USAGE_END\n"
         "    return false;\n}\n\n"
         "void* sexosRel32Target(void* from, void* to)\n{\n"
         "    // Only for code already in the pool: inside an assembler's own buffer a distance\n"
         "    // is between two places that move together, and LinkBuffer scans that buffer whole.\n"
         "    auto* end = static_cast<uint8_t*>(from);\n"
         "    WTF_ALLOW_UNSAFE_BUFFER_USAGE_BEGIN\n"
         "    if (!isJITPC(end - 4) || !isJITPC(end + 1))\n        return to;\n"
         "    auto refused = [&](void* target) {\n"
         "        int32_t distance = static_cast<int32_t>(static_cast<uint8_t*>(target) - end);\n"
         "        return sexosRefusesCode(end - 4, &distance, 4);\n    };\n"
         "    if (!refused(to))\n        return to;\n"
         "    // A jump to `to` somewhere else in the pool. Its own distance, and the distance to\n"
         "    // it, are other numbers; if one of them is refused too, the next place gives others.\n"
         "    for (unsigned attempt = 0; attempt < 64; ++attempt) {\n"
         "        auto handle = ExecutableAllocator::singleton().allocate(16, JITCompilationMustSucceed);\n"
         "        if (!handle)\n            break;\n"
         "        auto* stub = static_cast<uint8_t*>(handle->start().untaggedPtr());\n"
         "        uint8_t code[16];\n"
         "        memset(code, 0xCC, sizeof(code));\n"
         "        code[0] = 0xE9;\n"
         "        int32_t distance = static_cast<int32_t>(static_cast<uint8_t*>(to) - (stub + 5));\n"
         "        memcpy(code + 1, &distance, 4);\n"
         "        // Kept for the life of the program either way: a refused place is not handed out again.\n"
         "        handle->ref();\n"
         "        if (sexosRefusesCode(stub, code, sizeof(code)) || refused(stub))\n            continue;\n"
         "        performJITMemcpy<jitMemcpyRepatch>(stub, code, sizeof(code));\n"
         "        static unsigned told;\n"
         "        if (told++ < 8)\n            dataLogLn(\"[jsc.code.rerouted] a distance that held refused bytes goes by way of \", RawPointer(stub));\n"
         "        return stub;\n    }\n"
         "    WTF_ALLOW_UNSAFE_BUFFER_USAGE_END\n"
         "    dataLogLn(\"SexOS: no place found for a jump around refused bytes\");\n"
         "    CRASH();\n}\n"
         "#endif // OS(SEXOS)\n\n"
         "} // namespace JSC\n",
         "sexosRefusesSeam")
    x86 = wk / "Source/JavaScriptCore/assembler/X86Assembler.h"
    edit(x86, "    static void setRel32(void* from, void* to)\n    {\n",
         "    static void setRel32(void* from, void* to)\n    {\n#if OS(SEXOS)\n        to = sexosRel32Target(from, to);\n#endif\n",
         "to = sexosRel32Target(from, to);")
    edit(x86, "        uint8_t* dstPtr = std::bit_cast<uint8_t*>(to);\n        intptr_t distance = (intptr_t)(dstPtr - (ptr + 5));\n#if ENABLE(MPROTECT_RX_TO_RWX)\n        uint8_t buffer[5];\n        buffer[0] = static_cast<uint8_t>(OP_JMP_rel32);",
         "#if OS(SEXOS)\n        to = sexosRel32Target(ptr + 5, to);\n#endif\n"
         "        uint8_t* dstPtr = std::bit_cast<uint8_t*>(to);\n        intptr_t distance = (intptr_t)(dstPtr - (ptr + 5));\n#if ENABLE(MPROTECT_RX_TO_RWX)\n        uint8_t buffer[5];\n        buffer[0] = static_cast<uint8_t>(OP_JMP_rel32);",
         "to = sexosRel32Target(ptr + 5, to);")
    edit(wk / "Source/JavaScriptCore/assembler/LinkBuffer.cpp",
         "    void* code = m_code.dataLocation();\n#if CPU(ARM64)\n    RELEASE_ASSERT(roundUpToMultipleOf<Assembler::instructionSize>(code) == code);\n#endif\n    performJITMemcpy<jitMemcpyRepatch>(code, buffer.data(), buffer.codeSize());\n",
         "    void* code = m_code.dataLocation();\n#if CPU(ARM64)\n    RELEASE_ASSERT(roundUpToMultipleOf<Assembler::instructionSize>(code) == code);\n#endif\n"
         "#if OS(SEXOS)\n"
         "    // Code the system would refuse to make executable is given up here, the way a\n"
         "    // compile is when executable memory runs out: its callers know that path.\n"
         "    if (sexosRefusesCode(code, buffer.data(), buffer.codeSize())) {\n"
         "        static unsigned told;\n"
         "        if (told++ < 8)\n            dataLogLn(\"[jsc.code.refused] generated code of \", buffer.codeSize(), \" bytes holds bytes the system refuses; this compile is given up\");\n"
         "        RELEASE_ASSERT(effort == JITCompilationCanFail);\n"
         "        m_didAllocate = false;\n"
         "        if (m_executableMemory) {\n            m_executableMemory = nullptr;\n            m_code = CodePtr<LinkBufferPtrTag>();\n        }\n"
         "        return;\n    }\n#endif\n"
         "    performJITMemcpy<jitMemcpyRepatch>(code, buffer.data(), buffer.codeSize());\n",
         "sexosRefusesCode(code, buffer.data(), buffer.codeSize())")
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
