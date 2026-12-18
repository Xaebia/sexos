/* SPDX-License-Identifier: GPL-3.0-only */
/*
 * C ABI bridge between Kaleidoscope (apps/web) and WebKit's real
 * JavaScriptCore (ports/jsc, webkitglib/2.54 JSCOnly).
 */
#ifndef SEXOS_JSC_BRIDGE_H
#define SEXOS_JSC_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SexosJscVm SexosJscVm;

/* Host dispatch callback registered onto globalThis.__sexos_host(op, arg). */
typedef int32_t (*SexosJscHostCallback)(
    void *userdata,
    const char *op,
    const char *arg,
    char *out_buf,
    size_t out_cap,
    size_t *out_len
);

SexosJscVm *sexos_jsc_create(SexosJscHostCallback cb, void *userdata);
void sexos_jsc_destroy(SexosJscVm *vm);

/*
 * Evaluates UTF-8 JS source in `vm`.
 * Returns 0 on success (result string copied to `out_buf`), or <0 on exception
 * (error string copied to `out_buf`).
 */
int32_t sexos_jsc_eval(
    SexosJscVm *vm,
    const char *source,
    const char *source_url,
    char *out_buf,
    size_t out_cap,
    size_t *out_len
);

/* Explicit JSEvaluateScript wrapper with starting line number and safepoint guard. */
int32_t sexos_jsc_eval_script(
    SexosJscVm *vm,
    const char *source,
    const char *source_url,
    int32_t starting_line,
    char *out_buf,
    size_t out_cap,
    size_t *out_len
);

int32_t sexos_jsc_gc(SexosJscVm *vm);
int32_t sexos_jsc_is_available(void);
const char *sexos_jsc_runtime_version(void);

#ifdef __cplusplus
}
#endif

#endif /* SEXOS_JSC_BRIDGE_H */
