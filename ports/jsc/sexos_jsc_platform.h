/* SPDX-License-Identifier: GPL-3.0-only */
#ifndef SEXOS_JSC_PLATFORM_H
#define SEXOS_JSC_PLATFORM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <atomic>
extern "C" {
#else
#include <stdatomic.h>
#endif

/*
 * SexOS JavaScriptCore & WebAssembly non-signal platform contract.
 *
 * SexOS has no POSIX signal delivery (sigaction records handlers for API
 * compatibility, never delivers SIGUSR1/SIGSEGV/SIGBUS) and forbids WRPKRU
 * (0F 01 EF) in userspace code. Therefore JSC and WTF MUST disable:
 *   - signal-based thread suspension (USE(PTHREAD_SIGNALS_FOR_SUSPENSION))
 *   - signal-based Wasm bounds-check trap handlers (ENABLE(SIGNAL_HANDLERS))
 *   - PKRU / memory protection-key JIT write protection (WRPKRU)
 */
#define SEXOS_WEBKIT_PLATFORM 1
#define SEXOS_JSC_COOPERATIVE_SAFEPOINT 1
#define SEXOS_JSC_WASM_BOUNDS_CHECK 1
#define SEXOS_NO_WRPKRU 1

#ifndef ENABLE_SIGNAL_HANDLERS
#define ENABLE_SIGNAL_HANDLERS 0
#endif

#ifndef USE_PTHREAD_SIGNALS_FOR_SUSPENSION
#define USE_PTHREAD_SIGNALS_FOR_SUSPENSION 0
#endif

/* Implemented in crates/sex-libc/src/pthread_ext.rs */
int sexos_jsc_stack_bounds(void **out_origin, void **out_end);
int sched_yield(void);

/* ── Non-signal cooperative GC safepoints ───────────────────────────────── */

typedef enum SexosJscSafepointState {
    SEXOS_SAFEPOINT_RUNNING = 0,
    SEXOS_SAFEPOINT_REQUESTED = 1,
} SexosJscSafepointState;

typedef struct SexosJscSafepointControl {
#ifdef __cplusplus
    std::atomic<uint32_t> requested;
    std::atomic<uint32_t> active_mutators;
    std::atomic<uint32_t> parked_mutators;
    std::atomic<uint64_t> epoch;
#else
    _Atomic uint32_t requested;
    _Atomic uint32_t active_mutators;
    _Atomic uint32_t parked_mutators;
    _Atomic uint64_t epoch;
#endif
} SexosJscSafepointControl;

extern SexosJscSafepointControl g_sexos_jsc_safepoint;

static inline uint64_t sexos_jsc_safepoint_epoch(void) {
#ifdef __cplusplus
    return g_sexos_jsc_safepoint.epoch.load(std::memory_order_acquire);
#else
    return atomic_load_explicit(&g_sexos_jsc_safepoint.epoch, memory_order_acquire);
#endif
}

static inline void sexos_jsc_mutator_enter(void) {
#ifdef __cplusplus
    g_sexos_jsc_safepoint.active_mutators.fetch_add(1, std::memory_order_acq_rel);
#else
    atomic_fetch_add_explicit(&g_sexos_jsc_safepoint.active_mutators, 1, memory_order_acq_rel);
#endif
}

static inline void sexos_jsc_mutator_leave(void) {
#ifdef __cplusplus
    g_sexos_jsc_safepoint.active_mutators.fetch_sub(1, std::memory_order_acq_rel);
#else
    atomic_fetch_sub_explicit(&g_sexos_jsc_safepoint.active_mutators, 1, memory_order_acq_rel);
#endif
}

static inline void sexos_jsc_safepoint_poll(void) {
#ifdef __cplusplus
    if (g_sexos_jsc_safepoint.requested.load(std::memory_order_acquire) == SEXOS_SAFEPOINT_RUNNING)
        return;
    g_sexos_jsc_safepoint.parked_mutators.fetch_add(1, std::memory_order_acq_rel);
    while (g_sexos_jsc_safepoint.requested.load(std::memory_order_acquire) != SEXOS_SAFEPOINT_RUNNING)
        sched_yield();
    g_sexos_jsc_safepoint.parked_mutators.fetch_sub(1, std::memory_order_acq_rel);
#else
    if (atomic_load_explicit(&g_sexos_jsc_safepoint.requested, memory_order_acquire) == SEXOS_SAFEPOINT_RUNNING)
        return;
    atomic_fetch_add_explicit(&g_sexos_jsc_safepoint.parked_mutators, 1, memory_order_acq_rel);
    while (atomic_load_explicit(&g_sexos_jsc_safepoint.requested, memory_order_acquire) != SEXOS_SAFEPOINT_RUNNING)
        sched_yield();
    atomic_fetch_sub_explicit(&g_sexos_jsc_safepoint.parked_mutators, 1, memory_order_acq_rel);
#endif
}

static inline void sexos_jsc_request_safepoint(void) {
#ifdef __cplusplus
    g_sexos_jsc_safepoint.requested.store(SEXOS_SAFEPOINT_REQUESTED, std::memory_order_release);
    while (g_sexos_jsc_safepoint.parked_mutators.load(std::memory_order_acquire)
           < g_sexos_jsc_safepoint.active_mutators.load(std::memory_order_acquire))
        sched_yield();
    g_sexos_jsc_safepoint.epoch.fetch_add(1, std::memory_order_acq_rel);
#else
    atomic_store_explicit(&g_sexos_jsc_safepoint.requested, SEXOS_SAFEPOINT_REQUESTED, memory_order_release);
    while (atomic_load_explicit(&g_sexos_jsc_safepoint.parked_mutators, memory_order_acquire)
           < atomic_load_explicit(&g_sexos_jsc_safepoint.active_mutators, memory_order_acquire))
        sched_yield();
    atomic_fetch_add_explicit(&g_sexos_jsc_safepoint.epoch, 1, memory_order_acq_rel);
#endif
}

static inline void sexos_jsc_release_safepoint(void) {
#ifdef __cplusplus
    g_sexos_jsc_safepoint.requested.store(SEXOS_SAFEPOINT_RUNNING, std::memory_order_release);
#else
    atomic_store_explicit(&g_sexos_jsc_safepoint.requested, SEXOS_SAFEPOINT_RUNNING, memory_order_release);
#endif
}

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
