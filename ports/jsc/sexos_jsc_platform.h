/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef SEXOS_JSC_PLATFORM_H
#define SEXOS_JSC_PLATFORM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * SexOS JavaScriptCore & WebAssembly non-signal platform contract.
 *
 * SexOS has no POSIX signal delivery (sigaction records handlers for API
 * compatibility, never delivers SIGUSR1/SIGSEGV/SIGBUS) and forbids WRPKRU
 * (0F 01 EF) in userspace code. Therefore JSC and WTF disable:
 *   - signal-based Wasm bounds-check trap handlers (ENABLE(SIGNAL_HANDLERS))
 *   - PKRU / memory protection-key JIT write protection (WRPKRU)
 */
#define SEXOS_WEBKIT_PLATFORM 1
#define SEXOS_JSC_WASM_BOUNDS_CHECK 1
#define SEXOS_NO_WRPKRU 1

#ifndef ENABLE_SIGNAL_HANDLERS
#define ENABLE_SIGNAL_HANDLERS 0
#endif

/* Implemented in crates/sex-libc/src/pthread_ext.rs */
int sexos_jsc_stack_bounds(void **out_origin, void **out_end);

/* ── Non-signal WebAssembly bounds-check and trap hook ──────────────────── */

typedef enum SexosWasmTrapCode {
    SEXOS_WASM_TRAP_NONE = 0,
    SEXOS_WASM_TRAP_OOB_MEMORY = 1,
    SEXOS_WASM_TRAP_DIV_BY_ZERO = 2,
    SEXOS_WASM_TRAP_INT_OVERFLOW = 3,
    SEXOS_WASM_TRAP_UNREACHABLE = 4,
    SEXOS_WASM_TRAP_INDIRECT_CALL_MISMATCH = 5,
    SEXOS_WASM_TRAP_STACK_OVERFLOW = 6,
} SexosWasmTrapCode;

typedef void (*SexosWasmTrapHandler)(SexosWasmTrapCode code, uintptr_t pc, void *userdata);

void sexos_jsc_wasm_register_trap_handler(SexosWasmTrapHandler handler, void *userdata);
void sexos_jsc_wasm_trap(SexosWasmTrapCode code, uintptr_t pc);

static inline int sexos_jsc_wasm_bounds_check(uint64_t offset, uint64_t access_bytes, uint64_t limit_bytes) {
    if (access_bytes > limit_bytes || offset > limit_bytes - access_bytes) {
        sexos_jsc_wasm_trap(SEXOS_WASM_TRAP_OOB_MEMORY, (uintptr_t)offset);
        return 0;
    }
    return 1;
}

/*
 * Explicit JIT write-protect hook without WRPKRU (0F 01 EF).
 * SexOS isolates executable code via sex_pdx::code seal / capability pages.
 */
static inline int sexos_jsc_jit_write_protect(int writable) {
    (void)writable;
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* SEXOS_JSC_PLATFORM_H */
