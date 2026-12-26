# SPDX-License-Identifier: GPL-3.0-only
# SexOS WebKit Platform Module (WTF + JavaScriptCore + PAL / WebCore foundation)
#
# Enforces SexOS's non-signal, no-WRPKRU, no-fork runtime contract across
# WTF, bmalloc/system-malloc, JavaScriptCore, PAL, and WebCore static targets.

set(SEXOS TRUE)
set(WTF_OS_SEXOS 1)
set(WTF_OS_UNIX 1)
set(WTF_PLATFORM_SEXOS 1)
set(UNIX TRUE)

# Cooperative safepoints and explicit bounds checks (no SIGUSR1/SIGSEGV/WRPKRU).
set(ENABLE_SIGNAL_HANDLERS OFF CACHE BOOL "" FORCE)
set(USE_PTHREAD_SIGNALS_FOR_SUSPENSION OFF CACHE BOOL "" FORCE)
set(USE_SYSTEM_MALLOC ON CACHE BOOL "" FORCE)
set(ENABLE_WRPKRU OFF CACHE BOOL "" FORCE)
set(ENABLE_JIT OFF CACHE BOOL "" FORCE)
set(ENABLE_C_LOOP ON CACHE BOOL "" FORCE)
set(ENABLE_DFG_JIT OFF CACHE BOOL "" FORCE)
set(ENABLE_FTL_JIT OFF CACHE BOOL "" FORCE)
set(ENABLE_SAMPLING_PROFILER OFF CACHE BOOL "" FORCE)
set(USE_LIBBACKTRACE OFF CACHE BOOL "" FORCE)

# POSIX surface supplied by crates/sex-libc + crates/sex-std
set(HAVE_SYS_STATVFS_H 1)
set(HAVE_PTHREAD_ATTR_GETSTACK 1)
set(HAVE_PTHREAD_GETATTR_NP 0)

set(SEXOS_PORT_DIR "${CMAKE_CURRENT_LIST_DIR}")

function(sexos_configure_webkit_target target_name)
    if (TARGET ${target_name})
        target_compile_definitions(${target_name} PRIVATE
            SEXOS_WEBKIT_PLATFORM=1
            WTF_OS_SEXOS=1
            WTF_PLATFORM_SEXOS=1
            ENABLE_SIGNAL_HANDLERS=0
            USE_PTHREAD_SIGNALS_FOR_SUSPENSION=0
            SEXOS_NO_WRPKRU=1
            SEXOS_JSC_COOPERATIVE_SAFEPOINT=1
            SEXOS_JSC_WASM_BOUNDS_CHECK=1
        )
        target_include_directories(${target_name} PRIVATE "${SEXOS_PORT_DIR}")
    endif ()
endfunction()
